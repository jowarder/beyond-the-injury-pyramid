"""Pool per-narrative primitives into mine-window text features (prereg Section 4.4).

For every origin (mine m, quarter t) with at least one eligible narrative in t-7..t:
  level  = feature on the pooled 8-quarter window
  drift  = feature on t-3..t minus feature on t-7..t-4 (0 plus an indicator if either half has < 2 narratives)
Rates and prevalences are shrunk with empirical-Bayes priors fitted on TRAINING origins only, per stratum
(coal/metal x subunit of the most recent narrative in the window). Every feature is then standardized
within calendar quarter across mines.

Rule-based block (this file): R1-R10. Embedding (E1-E3) and LLM (F1-F4) blocks plug into the same
pooling through `extra_doc_cols` once their per-narrative outputs exist.

Inputs : data/processed/narratives_eligible.parquet, doc_rules.parquet, doc_minhash.npy, panel.parquet
Output : data/processed/text_R.parquet
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

WORD = re.compile(r"[a-z0-9']+")
JACCARD_TEMPLATE = 0.8

# feature -> (kind, numerator column, exposure column); kind: gp = gamma-Poisson rate, bb = beta-binomial
SHRINK = {
    "R1_hedge": ("gp", "n_hedge", "n_tokens"),
    "R2a_num": ("gp", "n_num", "n_tokens"),
    "R2b_ent": ("gp", "n_ent", "n_tokens"),
    "R2c_equip": ("gp", "n_equip", "n_docs"),
    "R3_passive": ("bb", "n_passive", "n_finite"),
    "R4_agency": ("bb", "agency", "n_docs"),
    "R5_causal": ("gp", "n_causal", "n_tokens"),
    "R6_normal": ("gp", "n_normal", "n_tokens"),
    "R9_template": ("bb", "templated", "n_docs"),
}
SUMS = ["n_hedge", "n_num", "n_ent", "n_equip", "n_passive", "n_finite", "agency", "n_causal", "n_normal",
        "n_tokens", "n_chars", "fk_words", "fk_sents", "fk_syll"]


# ------------------------------------------------------------------ MTLD (McCarthy & Jarvis, 2010)
def _mtld_pass(words, thr=0.72):
    factors, types, count = 0.0, set(), 0
    for w in words:
        count += 1
        types.add(w)
        if len(types) / count <= thr:
            factors += 1
            types, count = set(), 0
    if count:
        ttr = len(types) / count
        factors += (1 - ttr) / (1 - thr) if ttr < 1 else 0
    return len(words) / factors if factors else np.nan


def mtld(words, thr=0.72):
    if len(words) < 10:
        return np.nan
    return np.nanmean([_mtld_pass(words, thr), _mtld_pass(words[::-1], thr)])


# ------------------------------------------------------------------ templating (MinHash near-duplicates)
def template_partners(mh: np.ndarray, mine: np.ndarray, q: np.ndarray, bands: int = 16) -> list[np.ndarray]:
    """For each narrative, the row indices of same-mine narratives within 7 quarters whose estimated
    Jaccard similarity (share of equal MinHash values) is >= 0.8. Candidates come from banded LSH
    (16 bands x 8 rows), then every candidate is verified on all 128 values."""
    from collections import defaultdict
    partners = [np.empty(0, dtype=np.int64) for _ in range(len(mh))]
    r = mh.shape[1] // bands
    for m in np.unique(mine):
        idx = np.flatnonzero(mine == m)
        if len(idx) < 2:
            continue
        cand = defaultdict(set)
        for b in range(bands):
            buckets = defaultdict(list)
            for i in idx:
                buckets[mh[i, b * r:(b + 1) * r].tobytes()].append(i)
            for members in buckets.values():
                if len(members) > 1:
                    for i in members:
                        cand[i].update(members)
        for i, cs in cand.items():
            c = np.array(sorted(cs - {i}), dtype=np.int64)
            jac = (mh[c] == mh[i]).mean(1)
            partners[i] = c[(jac >= JACCARD_TEMPLATE) & (np.abs(q[c] - q[i]) <= 7)]
    return partners


# ------------------------------------------------------------------ empirical Bayes
def fit_prior(k, n, kind):
    k, n = np.asarray(k, float), np.asarray(n, float)
    ok = n > 0
    k, n = k[ok], n[ok]
    if len(n) < 20:
        return None
    mu = k.sum() / n.sum()
    r = k / n
    s2 = np.sum(n * (r - mu) ** 2) / n.sum()
    nbar = n.mean()
    if kind == "gp":
        tau2 = max(s2 - mu / nbar, 1e-12)
        return ("gp", mu ** 2 / tau2, mu / tau2)
    mu = min(max(mu, 1e-6), 1 - 1e-6)
    tau2 = max(s2 - mu * (1 - mu) / nbar, 1e-12)
    ab = max(mu * (1 - mu) / tau2 - 1, 1e-6)
    return ("bb", mu * ab, (1 - mu) * ab)


def shrink(k, n, prior):
    k, n = np.asarray(k, float), np.asarray(n, float)
    if prior is None:
        return np.where(n > 0, k / np.maximum(n, 1e-12), np.nan)
    kind, a, b = prior
    return (a + k) / (b + n) if kind == "gp" else (a + k) / (a + b + n)


# ------------------------------------------------------------------ pooling
def pool(doc: pd.DataFrame, panel: pd.DataFrame, partners, words) -> pd.DataFrame:
    """Return one row per origin with pooled sums for windows L (t-7..t), A (t-7..t-4), B (t-3..t)."""
    doc = doc.sort_values(["MINE_ID", "q"], kind="stable")
    rows = []
    origins = panel[["MINE_ID", "q"]].drop_duplicates()
    by_mine = {m: g for m, g in doc.groupby("MINE_ID", sort=False)}
    for m, og in origins.groupby("MINE_ID", sort=False):
        g = by_mine.get(m)
        if g is None:
            continue
        gq = g["q"].to_numpy()
        gidx = g.index.to_numpy()
        cs = {c: np.concatenate([[0], np.cumsum(g[c].to_numpy(float))]) for c in SUMS}
        strat = g["stratum"].to_numpy()
        for t in og["q"].to_numpy():
            out = {"MINE_ID": m, "q": int(t)}
            for name, lo, hi in (("L", t - 7, t), ("A", t - 7, t - 4), ("B", t - 3, t)):
                i0, i1 = np.searchsorted(gq, lo, "left"), np.searchsorted(gq, hi, "right")
                out[f"{name}_n_docs"] = i1 - i0
                for c in SUMS:
                    out[f"{name}_{c}"] = cs[c][i1] - cs[c][i0]
                if i1 - i0:
                    rows_w = gidx[i0:i1]
                    inwin = set(rows_w.tolist())
                    out[f"{name}_templated"] = sum(any(p in inwin for p in partners[r]) for r in rows_w)
                    out[f"{name}_mtld"] = mtld([w for r in rows_w for w in words[r]])
                    if name == "L":
                        out["stratum"] = strat[i1 - 1]
                else:
                    out[f"{name}_templated"], out[f"{name}_mtld"] = 0, np.nan
            if out["L_n_docs"]:
                rows.append(out)
    return pd.DataFrame(rows)


def features(P: pd.DataFrame, train_mask: np.ndarray) -> pd.DataFrame:
    F = P[["MINE_ID", "q"]].copy()
    priors = {}
    for feat, (kind, num, den) in SHRINK.items():
        for s, g in P[train_mask].groupby("stratum"):
            priors[(feat, s)] = fit_prior(g[f"L_{num}"], g[f"L_{den}"], kind)
    for w in ("L", "A", "B"):
        n = P[f"{w}_n_docs"].to_numpy(float)
        for feat, (kind, num, den) in SHRINK.items():
            val = np.full(len(P), np.nan)
            for s, idx in P.groupby("stratum").indices.items():
                val[idx] = shrink(P[f"{w}_{num}"].to_numpy()[idx], P[f"{w}_{den}"].to_numpy()[idx],
                                  priors.get((feat, s)))
            F[f"{w}:{feat}"] = val * (100 if kind == "gp" and den == "n_tokens" else 1)
        F[f"{w}:R7_mtld"] = P[f"{w}_mtld"]
        W, S, Y = (P[f"{w}_{c}"].to_numpy(float) for c in ("fk_words", "fk_sents", "fk_syll"))
        F[f"{w}:R8_fk"] = np.where(W > 0, 0.39 * W / np.maximum(S, 1) + 11.8 * Y / np.maximum(W, 1) - 15.59, np.nan)
        F[f"{w}:R10_len"] = np.where(n > 0, P[f"{w}_n_chars"] / np.maximum(n, 1), np.nan)
    return F


def standardize_by_quarter(df: pd.DataFrame, cols) -> pd.DataFrame:
    g = df.groupby("q")
    for c in cols:
        mu, sd = g[c].transform("mean"), g[c].transform("std")
        df[c] = (df[c] - mu) / sd.replace(0, np.nan)
    return df


def finalize(F: pd.DataFrame, P: pd.DataFrame) -> pd.DataFrame:
    base = ["R1_hedge", "R2a_num", "R2b_ent", "R2c_equip", "R3_passive", "R4_agency", "R5_causal",
            "R6_normal", "R7_mtld", "R8_fk", "R9_template", "R10_len"]
    out = F[["MINE_ID", "q"]].copy()
    for b in base:
        out[f"{b}_level"] = F[f"L:{b}"]
        out[f"{b}_drift"] = F[f"B:{b}"] - F[f"A:{b}"]
    out["drift_missing"] = ((P["A_n_docs"] < 2) | (P["B_n_docs"] < 2)).astype("int8").to_numpy()
    cols = [c for c in out.columns if c.startswith("R")]
    out = standardize_by_quarter(out, cols)
    for form in ("level", "drift"):  # R2 = mean of the three standardized components, restandardized
        out[f"R2_specificity_{form}"] = out[[f"R2a_num_{form}", f"R2b_ent_{form}", f"R2c_equip_{form}"]].mean(1)
    out = standardize_by_quarter(out, ["R2_specificity_level", "R2_specificity_drift"])
    drift_cols = [c for c in out.columns if c.endswith("_drift")]
    out.loc[out["drift_missing"] == 1, drift_cols] = 0.0
    out[[c for c in out.columns if c.startswith("R")]] = out[[c for c in out.columns if c.startswith("R")]].fillna(0.0)
    return out


def build(nar, prim, mh, panel, train_q_max):
    doc = prim.copy()
    doc["templated"] = 0
    doc["stratum"] = (nar["COAL_METAL_IND"].astype("string").fillna("?") + "|" +
                      nar["SUBUNIT_CD"].astype("string").fillna("?")).to_numpy()
    doc["n_docs"] = 1
    partners = template_partners(mh, doc["MINE_ID"].to_numpy(), doc["q"].to_numpy())
    words = [WORD.findall(t.lower()) for t in nar["text"].astype(str)]
    P = pool(doc, panel, partners, words)
    F = features(P, (P["q"] <= train_q_max).to_numpy())
    return finalize(F, P)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, default=ROOT / "data" / "processed")
    a = ap.parse_args()
    import loader
    rd = lambda f: loader.read_parquet(a.dir / f, note="06_text_window_features")  # noqa: E731
    nar, prim, panel = rd("narratives_eligible.parquet"), rd("doc_rules.parquet"), rd("panel.parquet")
    mh = np.load(loader.open_data(a.dir / "doc_minhash.npy", note="06_text_window_features"))
    train_q_max = int(panel.loc[panel["period"] == "train", "q"].max())
    out = build(nar, prim, mh, panel, train_q_max)
    out.to_parquet(a.dir / "text_R.parquet", index=False)
    print(out.describe().T.to_string())


if __name__ == "__main__":
    main()
