"""Non-overlapping prediction windows, unique-event metrics, mine-clustered bootstrap CIs.

Design facts (code/02_build_panel.py): origin t uses predictor quarters t-7..t, skips t+1,
outcome = any serious (degree 01/02) injury in quarters t+2..t+4 (3 quarters).
Holdout origins: 2023Q3..2024Q4 (6 origins) -> outcome quarters 2024Q1..2025Q4.

Non-overlapping rule: origins spaced 3 quarters apart have disjoint outcome windows, so a single
serious injury can make at most one positive observation per mine. The 6 holdout origins split into
3 phase-offset designs of 2 origins each:
  P1 = {2023Q3, 2024Q2}  outcomes 2024Q1-Q3 and 2024Q4-2025Q2
  P2 = {2023Q4, 2024Q3}  outcomes 2024Q2-Q4 and 2025Q1-Q3
  P3 = {2024Q1, 2024Q4}  outcomes 2024Q3-2025Q1 and 2025Q2-Q4
Primary non-overlapping estimate = mean of the metric over P1..P3 (each phase uses every mine once
per disjoint outcome window); per-phase values are reported too.
Strictest sensitivity: single origin quarter (one observation per mine).

Bootstrap: mines resampled with replacement (B reps) implemented as Poisson-free multinomial
counts per mine applied as row weights, which is identical to stacking resampled mines.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SERIOUS = {"01", "02"}


def qidx(year, quarter):
    return 4 * int(year) + int(quarter) - 1


def qlabel(q):
    q = int(q)
    return f"{q // 4}Q{q % 4 + 1}"


HOLD_ORIGINS = list(range(qidx(2023, 3), qidx(2024, 4) + 1))
PHASES = {f"P{i+1}": [HOLD_ORIGINS[i], HOLD_ORIGINS[i + 3]] for i in range(3)}


def clean_id(s):
    s = s.astype("string").str.strip().str.strip('"').str.strip()
    return s.str.lstrip("0").replace("", pd.NA)


def load_incidents(acc_paths):
    """Serious incidents: one row per serious-injury record, plus an incident key (mine, date)."""
    acc = pd.concat([pd.read_parquet(p, columns=["MINE_ID", "ACCIDENT_DT", "DEGREE_INJURY_CD", "DOCUMENT_NO"])
                     for p in acc_paths], ignore_index=True)
    acc["MINE_ID"] = clean_id(acc["MINE_ID"])
    deg = acc["DEGREE_INJURY_CD"].astype("string").str.strip().str.strip('"')
    deg = pd.to_numeric(deg, errors="coerce").astype("Int64").astype("string").str.zfill(2)
    acc = acc[deg.isin(SERIOUS)].copy()
    acc["deg"] = deg[acc.index]
    acc["date"] = pd.to_datetime(acc["ACCIDENT_DT"].astype("string").str.strip('"'), format="%m/%d/%Y", errors="coerce")
    acc = acc.dropna(subset=["MINE_ID", "date"])
    acc["q"] = acc["date"].dt.year * 4 + acc["date"].dt.quarter - 1
    acc["DOCUMENT_NO"] = acc["DOCUMENT_NO"].astype("string").str.strip('"')
    acc = acc.drop_duplicates("DOCUMENT_NO")
    return acc[["MINE_ID", "date", "q", "deg", "DOCUMENT_NO"]].reset_index(drop=True)


# ------------------------------------------------------------------ weighted metrics
def _groups(s):
    """Sort descending by score; return order and group boundaries of tied scores."""
    o = np.argsort(-s, kind="mergesort")
    ss = s[o]
    brk = np.r_[0, np.flatnonzero(np.diff(ss) != 0) + 1, len(ss)]
    return o, brk


def rank_metrics(y, s, w=None, ks=(0.01, 0.05)):
    """AUROC, AUPRC (average precision, sklearn convention), top-k% precision/lift/recall.
    Ties at the top-k cutoff are split proportionally (expected value under random tie-breaking)."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    o, brk = _groups(s)
    yw, ww = (y * w)[o], w[o]
    cp = np.add.reduceat(yw, brk[:-1])  # positive weight per tie group
    cw = np.add.reduceat(ww, brk[:-1])
    cn = cw - cp
    P, Wt = cp.sum(), cw.sum()
    N = Wt - P
    out = {}
    # AUROC (higher score earlier); negatives ranked below = N - cumulative negatives through group
    cum_n = np.cumsum(cn)
    neg_below = N - cum_n
    out["auroc"] = float((cp * neg_below + 0.5 * cp * cn).sum() / (P * N)) if P > 0 and N > 0 else np.nan
    tp, al = np.cumsum(cp), np.cumsum(cw)
    out["auprc"] = float((cp / P * (tp / al)).sum()) if P > 0 else np.nan
    prev = P / Wt
    out["prevalence"] = float(prev)
    for k in ks:
        K = k * Wt
        before = np.r_[0, al[:-1]]
        frac = np.clip(np.divide(K - before, cw, out=np.zeros_like(cw), where=cw > 0), 0, 1)
        TP = (frac * cp).sum()
        tag = f"top{int(round(k * 100))}"
        out[f"{tag}_precision"] = float(TP / K)
        out[f"{tag}_lift"] = float(TP / K / prev) if prev > 0 else np.nan
        out[f"{tag}_recall"] = float(TP / P) if P > 0 else np.nan
    return out


def calib_metrics(y, p, w=None):
    """Brier, observed/expected ratio, calibration intercept (calibration-in-the-large, slope fixed at 1)
    and calibration slope (weighted logistic recalibration of logit p)."""
    y = np.asarray(y, float)
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    w = np.ones_like(y) if w is None else np.asarray(w, float)
    lp = np.log(p / (1 - p))
    out = {"brier": float((w * (p - y) ** 2).sum() / w.sum()),
           "oe_ratio": float((w * y).sum() / (w * p).sum())}
    # slope: fit y ~ a + b*lp by Newton
    X = np.c_[np.ones_like(lp), lp]
    beta = np.array([0.0, 1.0])
    for _ in range(50):
        eta = X @ beta
        mu = 1 / (1 + np.exp(-eta))
        g = X.T @ (w * (y - mu))
        H = (X * (w * mu * (1 - mu))[:, None]).T @ X
        step = np.linalg.solve(H, g)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    out["cal_slope"] = float(beta[1])
    # intercept with offset lp
    a = 0.0
    for _ in range(50):
        mu = 1 / (1 + np.exp(-(a + lp)))
        g = (w * (y - mu)).sum()
        h = (w * mu * (1 - mu)).sum()
        a += g / h
        if abs(g / h) < 1e-10:
            break
    out["cal_intercept"] = float(a)
    return out


def unique_event_metrics(df, score, inc, ks=(0.01, 0.05), w_mine=None, seed=0):
    """Unique-event view of a top-k% flag list.

    df: evaluation rows (MINE_ID, q, Y); inc: serious-injury records (MINE_ID, q, date, DOCUMENT_NO).
    An incident is 'eligible' if it falls in the outcome window (t+2..t+4) of at least one evaluated
    row of its mine; it is 'captured' if at least one such covering row is flagged.
    Incident key = (MINE_ID, date) (several injured workers in one event count once).
    w_mine: optional bootstrap multiplicity per MINE_ID (Series); rows and incidents inherit it.
    Ties at the cutoff are broken by a fixed random jitter (seeded)."""
    d = df[["MINE_ID", "q", "Y"]].copy()
    d["s"] = np.asarray(score, float)
    d["w"] = 1.0 if w_mine is None else d["MINE_ID"].map(w_mine).fillna(0).to_numpy()
    d = d[d["w"] > 0]
    rng = np.random.default_rng(seed)
    d["jit"] = rng.random(len(d))
    d = d.sort_values(["s", "jit"], ascending=False)
    cumw = d["w"].cumsum().to_numpy()
    Wt = cumw[-1]
    # incidents x covering rows
    ik = inc.drop_duplicates(["MINE_ID", "date"])[["MINE_ID", "q", "date"]].copy()
    ik = ik[ik["MINE_ID"].isin(d["MINE_ID"])]
    rows = d[["MINE_ID", "q"]].reset_index().rename(columns={"index": "rid", "q": "t"})
    m = ik.merge(rows, on="MINE_ID")
    m = m[(m["q"] >= m["t"] + 2) & (m["q"] <= m["t"] + 4)]
    eligible = m.drop_duplicates(["MINE_ID", "date"])
    wi = eligible["MINE_ID"].map(d.groupby("MINE_ID")["w"].first())
    n_inc = wi.sum()
    out = {"unique_incidents": float(n_inc),
           "positive_rows": float((d["Y"] * d["w"]).sum()),
           "mines_with_incident": float(d[d["Y"] == 1].groupby("MINE_ID")["w"].first().sum()),
           "mines_evaluated": float(d.groupby("MINE_ID")["w"].first().sum())}
    for k in ks:
        tag = f"top{int(round(k * 100))}"
        flag_idx = d.index[cumw <= np.ceil(k * Wt - 1e-9) + 1e-9]
        fl = d.loc[flag_idx]
        cap = m[m["rid"].isin(flag_idx)].drop_duplicates(["MINE_ID", "date"])
        mw = d.groupby("MINE_ID")["w"].first()
        out[f"{tag}_rows_flagged"] = float(fl["w"].sum())
        out[f"{tag}_positive_rows_flagged"] = float((fl["Y"] * fl["w"]).sum())
        out[f"{tag}_distinct_mines_flagged"] = float(mw.reindex(fl["MINE_ID"].unique()).sum())
        out[f"{tag}_distinct_pos_mines_flagged"] = float(mw.reindex(fl.loc[fl["Y"] == 1, "MINE_ID"].unique()).sum())
        capw = cap["MINE_ID"].map(mw).sum()
        out[f"{tag}_unique_incidents_captured"] = float(capw)
        out[f"{tag}_unique_incident_recall"] = float(capw / n_inc) if n_inc > 0 else np.nan
    return out


def mine_weights(mines, B, seed=20261216):
    """B x n_mines multiplicity matrix from resampling mines with replacement."""
    rng = np.random.default_rng(seed)
    n = len(mines)
    W = np.zeros((B, n), dtype=np.int32)
    for b in range(B):
        W[b] = np.bincount(rng.integers(0, n, n), minlength=n)
    return W


def pct_ci(vals, alpha=0.05):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return (np.nan, np.nan)
    return (float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2)))
