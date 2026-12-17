"""Compare baseline B with B + text block T (prereg Section 5; docs/REDESIGN.md A1).

Training-period only unless --final is given (that mode is used once, after tag stage2-frozen and the
holdout unlock).

Folds: forward-chaining by validation origin year v. A fold trains on origins whose outcome window
(t+2..t+4) ends before the validation year starts with one quarter to spare: q <= 4v - 6.
Hyper-parameters: the same random configurations from one frozen search space for every block,
chosen by mean AUPRC over folds.

Pseudo-holdouts (A1): for v in 2019..2022, configs are chosen on folds 2016..v-1 only, then the model is
refit on q <= 4v-6 and scored on year v. Delta AUPRC with a mine-clustered bootstrap.

Usage: python code/07_model.py [--n-config 60] [--blocks B,B+T] [--out results/model_dev.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402

SEED = 20261208
FOLD_YEARS = list(range(2016, 2023))
PSEUDO_YEARS = [2019, 2020, 2021, 2022]


def search_space(n, seed=SEED):
    r = np.random.default_rng(seed)
    return [dict(learning_rate=float(10 ** r.uniform(-2.3, -1)), num_leaves=int(r.integers(8, 128)),
                 min_child_samples=int(r.integers(20, 400)), feature_fraction=float(r.uniform(0.4, 1.0)),
                 bagging_fraction=float(r.uniform(0.5, 1.0)), bagging_freq=1,
                 lambda_l2=float(10 ** r.uniform(-3, 2)), max_depth=int(r.choice([-1, 4, 6, 8])),
                 n_estimators=int(r.integers(150, 800)))
            for _ in range(n)]


def load(pop="primary"):
    panel = loader.read_parquet("data/processed/panel.parquet", note="07_model")
    tr = loader.read_parquet("data/processed/text_R.parquet", note="07_model")
    df = panel.merge(tr, on=["MINE_ID", "q"], how="left")
    df = df[df["period"] == "train"]
    if pop == "primary":
        df = df[df["eligible_primary"] == 1]
    return df.reset_index(drop=True)


def blocks(df):
    B = [c for c in df.columns if c.startswith("B_")]
    T = [c for c in df.columns if c.startswith("R") and (c.endswith("_level") or c.endswith("_drift"))
         and not c.startswith(("R2a", "R2b", "R2c"))] + ["drift_missing"]
    return {"B": B, "B+T": B + T}


def fit_predict(Xtr, ytr, Xte, params):
    p = dict(objective="binary", verbose=-1, seed=SEED, deterministic=True, n_jobs=4, **params)
    n = p.pop("n_estimators")
    m = lgb.train(p, lgb.Dataset(Xtr, ytr, free_raw_data=False), num_boost_round=n)
    return m.predict(Xte)


def train_mask(df, v):
    return df["q"].to_numpy() <= 4 * v - 6


def cv_scores(df, cols, configs, years):
    y = df["Y"].to_numpy()
    out = np.zeros((len(configs), len(years)))
    for j, v in enumerate(years):
        tr, va = train_mask(df, v), (df["year"] == v).to_numpy()
        for i, c in enumerate(configs):
            out[i, j] = average_precision_score(y[va], fit_predict(df.loc[tr, cols], y[tr], df.loc[va, cols], c))
    return out


def cluster_boot(y, p0, p1, mines, n=2000, seed=SEED):
    r = np.random.default_rng(seed)
    um, inv = np.unique(mines, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(um))]
    d = []
    for _ in range(n):
        idx = np.concatenate([groups[k] for k in r.integers(0, len(um), len(um))])
        if y[idx].sum() == 0:
            continue
        d.append(average_precision_score(y[idx], p1[idx]) - average_precision_score(y[idx], p0[idx]))
    d = np.array(d)
    return {"ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))], "p_one_sided": float((d <= 0).mean())}


def pseudo_holdouts(df, B, configs):
    res = []
    y = df["Y"].to_numpy()
    years = [u for u in FOLD_YEARS if u < max(PSEUDO_YEARS)]
    S = {k: cv_scores(df, cols, configs, years) for k, cols in B.items()}  # computed once, reused below
    for v in PSEUDO_YEARS:
        use = [j for j, u in enumerate(years) if u < v]
        best = {k: configs[int(S[k][:, use].mean(1).argmax())] for k in B}
        tr, te = train_mask(df, v), (df["year"] == v).to_numpy()
        pr = {k: fit_predict(df.loc[tr, cols], y[tr], df.loc[te, cols], best[k]) for k, cols in B.items()}
        a = {k: float(average_precision_score(y[te], p)) for k, p in pr.items()}
        row = {"year": v, "n": int(te.sum()), "events": int(y[te].sum()), "base_rate": float(y[te].mean()),
               "auprc": a, "auroc": {k: float(roc_auc_score(y[te], p)) for k, p in pr.items()},
               "delta": a["B+T"] - a["B"], "rel_lift": (a["B+T"] - a["B"]) / a["B"]}
        row.update(cluster_boot(y[te], pr["B"], pr["B+T"], df.loc[te, "MINE_ID"].to_numpy(), n=500))
        print(json.dumps(row), flush=True)
        res.append(row)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-config", type=int, default=60)
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "model_dev.json")
    a = ap.parse_args()
    df = load()
    B = blocks(df)
    print({k: len(v) for k, v in B.items()}, "rows", len(df), "events", int(df["Y"].sum()), flush=True)
    configs = search_space(a.n_config)
    res = {"n_config": a.n_config, "rows": len(df), "events": int(df["Y"].sum()),
           "pseudo_holdouts": pseudo_holdouts(df, B, configs)}
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
