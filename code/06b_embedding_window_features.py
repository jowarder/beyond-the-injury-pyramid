"""Embedding window features E1-E3 (prereg Section 4.4).

For each origin (mine m, quarter t) with eligible narratives in t-7..t (L), halves A = t-7..t-4, B = t-3..t:
  E1 excess centroid drift : cosine distance between the A and B centroids minus its mean over 200 random
                             relabelings of the same narratives into groups of the same sizes (needs >= 2 per half)
  E2 dispersion            : mean cosine distance of each narrative to the leave-one-out centroid of its window
                             (leave-one-out removes the small-window bias); level on L, drift = B - A
  E3 distance from peers   : cosine distance from the mine's window centroid to the centroid of all other
                             mines' narratives in the same stratum (coal/metal x subunit) and quarters; level on
                             L, drift = B - A
All features are standardized within calendar quarter; drift forms are 0 with drift_missing = 1 when a half
has fewer than 2 narratives (same rule as R features).

Output: data/processed/text_E_<emb>.parquet
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402
import progress  # noqa: E402

SEED = 20261208
NPERM = 200


def unit(v):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-12)


def cosdist(a, b):
    return 1.0 - float(unit(a) @ unit(b))


def loo_dispersion(X):
    if len(X) < 2:
        return np.nan
    s = X.sum(0)
    loo = unit(s[None, :] - X)
    return float(np.mean(1.0 - np.sum(unit(X) * loo, 1)))


def excess_drift(X, nA, rng):
    """X: rows of half A first (nA rows), then half B."""
    n = len(X)
    G = X @ X.T
    def cos_from_ind(I, J):  # rows of I, J are 0/1 indicators
        num = np.einsum("ij,ij->i", I @ G, J)
        da = np.einsum("ij,ij->i", I @ G, I)
        db = np.einsum("ij,ij->i", J @ G, J)
        return num / np.sqrt(np.maximum(da * db, 1e-24))
    real = np.zeros((1, n)); real[0, :nA] = 1
    obs = 1.0 - cos_from_ind(real, 1 - real)[0]
    perm = np.zeros((NPERM, n))
    for k in range(NPERM):
        perm[k, rng.choice(n, nA, replace=False)] = 1
    null = 1.0 - cos_from_ind(perm, 1 - perm)
    return float(obs - null.mean())


def build(nar, E, panel):
    rng = np.random.default_rng(SEED)
    E = E.astype(np.float32)
    nar = nar.reset_index(drop=True)
    strat = (nar["COAL_METAL_IND"].astype("string").fillna("?") + "|" +
             nar["SUBUNIT_CD"].astype("string").fillna("?")).to_numpy()
    q = nar["q"].to_numpy()
    # stratum x quarter embedding sums, cumulative over quarters for fast window sums
    q0, q1 = int(q.min()), int(q.max())
    S = {}
    for s in np.unique(strat):
        idx = np.flatnonzero(strat == s)
        a = np.zeros((q1 - q0 + 2, E.shape[1]), np.float64)
        np.add.at(a, q[idx] - q0 + 1, E[idx])
        S[s] = np.cumsum(a, 0)

    def stratum_sum(s, lo, hi):
        c = S[s]
        lo, hi = max(lo, q0), min(hi, q1)
        if hi < lo:
            return np.zeros(E.shape[1])
        return c[hi - q0 + 1] - c[lo - q0]

    order = nar.sort_values(["MINE_ID", "q"], kind="stable").index.to_numpy()
    groups = nar.loc[order].groupby("MINE_ID", sort=False).indices
    origins = panel[["MINE_ID", "q"]].drop_duplicates()
    rows, k, total = [], 0, len(origins)
    for m, og in origins.groupby("MINE_ID", sort=False):
        if m not in groups:
            k += len(og)
            continue
        idx = order[groups[m]]
        mq = q[idx]
        for t in og["q"].to_numpy():
            k += 1
            iL0, iL1 = np.searchsorted(mq, t - 7), np.searchsorted(mq, t, "right")
            if iL1 == iL0:
                continue
            iB0 = np.searchsorted(mq, t - 3)
            L, A, B = idx[iL0:iL1], idx[iL0:iB0], idx[iB0:iL1]
            s_last = strat[L[-1]]
            r = {"MINE_ID": m, "q": int(t)}
            r["E2_disp_level"] = loo_dispersion(E[L])
            own = E[L].sum(0)
            peers = stratum_sum(s_last, t - 7, t) - E[L][strat[L] == s_last].sum(0)
            r["E3_peer_level"] = cosdist(own, peers) if np.any(peers) else np.nan
            if len(A) >= 2 and len(B) >= 2:
                r["E1_excess_drift"] = excess_drift(E[np.concatenate([A, B])], len(A), rng)
                r["E2_disp_drift"] = loo_dispersion(E[B]) - loo_dispersion(E[A])
                pA = stratum_sum(s_last, t - 7, t - 4) - E[A][strat[A] == s_last].sum(0)
                pB = stratum_sum(s_last, t - 3, t) - E[B][strat[B] == s_last].sum(0)
                r["E3_peer_drift"] = cosdist(E[B].sum(0), pB) - cosdist(E[A].sum(0), pA)
                r["drift_missing_E"] = 0
            else:
                r["drift_missing_E"] = 1
            rows.append(r)
            if k % 20000 == 0:
                progress.update("Embedding window features", k, total, "running")
    progress.update("Embedding window features", total, total, "done")
    out = pd.DataFrame(rows)
    cols = ["E1_excess_drift", "E2_disp_level", "E2_disp_drift", "E3_peer_level", "E3_peer_drift"]
    for c in cols:
        if c not in out:
            out[c] = np.nan
        g = out.groupby("q")[c]
        out[c] = ((out[c] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="bge_large")
    a = ap.parse_args()
    d = ROOT / "data" / "processed"
    nar = loader.read_parquet(d / "narratives_eligible.parquet", note="06b")
    panel = loader.read_parquet(d / "panel.parquet", note="06b")
    E = np.load(loader.open_data(d / f"emb_{a.emb}.npy", note="06b"))
    assert len(E) == len(nar)
    out = build(nar, E, panel)
    out.to_parquet(d / f"text_E_{a.emb}.parquet", index=False)
    print(out.describe().T.to_string())


if __name__ == "__main__":
    main()
