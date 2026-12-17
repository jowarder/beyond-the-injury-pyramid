import json, numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
D = "/mnt/user-data/uploads/08Dec2026_research_paper/"
SEED = 20261208

def load(with_holdout=True):
    d = D + "data/processed/"
    panel = pd.read_parquet(d + "panel.parquet")
    R = pd.read_parquet(d + "text_R.parquet"); E = pd.read_parquet(d + "text_E_minilm.parquet"); C = pd.read_parquet(d + "text_C.parquet")
    df = panel.merge(R, on=["MINE_ID","q"], how="left").merge(E, on=["MINE_ID","q"], how="left").merge(C, on=["MINE_ID","q"], how="left")
    if not with_holdout: df = df[df["period"]=="train"]
    return df.reset_index(drop=True)

def blocks(df):
    B = [c for c in df.columns if c.startswith("B_")]
    R_lvl = [c for c in df.columns if c.startswith("R") and c.endswith("_level") and not c.startswith(("R2a","R2b","R2c"))]
    R_dr = [c.replace("_level","_drift") for c in R_lvl]
    T = R_lvl + R_dr + ["E2_disp_level","E3_peer_level"] + ["E1_excess_drift","E2_disp_drift","E3_peer_drift"] + ["drift_missing","drift_missing_E"]
    return B, T

def best_cfg(name):
    ps = json.load(open(D + "results/pseudo_holdouts.json"))
    cv = {k: np.array(v) for k, v in ps["cv_auprc"].items()}
    return ps["configs"][int(cv[name].mean(1).argmax())]

def lgb_fit_predict(Xtr, ytr, Xte, params, seed=SEED, n_jobs=4):
    p = dict(objective="binary", verbose=-1, seed=seed, deterministic=True, n_jobs=n_jobs, **params)
    n = p.pop("n_estimators")
    m = lgb.train(p, lgb.Dataset(Xtr, ytr), num_boost_round=n)
    return m.predict(Xte)

def boot_delta(y, p0, p1, mines, n=1000, seed=SEED):
    r = np.random.default_rng(seed)
    um, inv = np.unique(mines, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(um))]
    d = []
    for _ in range(n):
        idx = np.concatenate([groups[k] for k in r.integers(0, len(um), len(um))])
        if y[idx].sum() == 0: continue
        d.append(ap(y[idx], p1[idx]) - ap(y[idx], p0[idx]))
    d = np.array(d)
    return {"ci95": [float(np.quantile(d,.025)), float(np.quantile(d,.975))], "p_one_sided": float((d<=0).mean())}
