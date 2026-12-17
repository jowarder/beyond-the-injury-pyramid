"""Re-implementation of the frozen R6_normal pooling path of code/06_text_window_features.py
(gamma-Poisson EB shrinkage per stratum on training origins, x100, standardized within quarter)."""
import numpy as np, pandas as pd
D = "/mnt/user-data/uploads/08Dec2026_research_paper/data/processed/"

def fit_prior(k, n):
    k, n = np.asarray(k, float), np.asarray(n, float); ok = n > 0; k, n = k[ok], n[ok]
    if len(n) < 20: return None
    mu = k.sum()/n.sum(); r = k/n; s2 = np.sum(n*(r-mu)**2)/n.sum(); nbar = n.mean()
    tau2 = max(s2 - mu/nbar, 1e-12); return (mu**2/tau2, mu/tau2)

def shrink(k, n, pr):
    k, n = np.asarray(k, float), np.asarray(n, float)
    if pr is None: return np.where(n > 0, k/np.maximum(n,1e-12), np.nan)
    a, b = pr; return (a+k)/(b+n)

def load_docs():
    d = pd.read_parquet(D+"doc_rules.parquet", columns=["MINE_ID","q","COAL_METAL_IND","SUBUNIT_CD","n_normal","n_tokens"])
    d["stratum"] = d["COAL_METAL_IND"].astype("string").fillna("?") + "|" + d["SUBUNIT_CD"].astype("string").fillna("?")
    return d

def r6_features(doc, origins, train_q_max):
    doc = doc.sort_values(["MINE_ID","q"], kind="stable")
    rows = {k: [] for k in ("MINE_ID","q","L_k","L_n","A_k","A_n","B_k","B_n","A_d","B_d","stratum")}
    by = {m: g for m, g in doc.groupby("MINE_ID", sort=False)}
    for m, og in origins.groupby("MINE_ID", sort=False):
        g = by.get(m)
        if g is None: continue
        gq = g["q"].to_numpy(); st = g["stratum"].to_numpy()
        ck = np.r_[0, np.cumsum(g["n_normal"].to_numpy(float))]; cn = np.r_[0, np.cumsum(g["n_tokens"].to_numpy(float))]
        t = og["q"].to_numpy()
        def win(lo, hi):
            i0, i1 = np.searchsorted(gq, lo, "left"), np.searchsorted(gq, hi, "right"); return i0, i1
        L0, L1 = win(t-7, t); A0, A1 = win(t-7, t-4); B0, B1 = win(t-3, t)
        keep = (L1 - L0) > 0
        rows["MINE_ID"].append(np.full(keep.sum(), m)); rows["q"].append(t[keep])
        for nm, (i0, i1) in (("L",(L0,L1)),("A",(A0,A1)),("B",(B0,B1))):
            rows[nm+"_k"].append((ck[i1]-ck[i0])[keep]); rows[nm+"_n"].append((cn[i1]-cn[i0])[keep])
        rows["A_d"].append((A1-A0)[keep]); rows["B_d"].append((B1-B0)[keep])
        rows["stratum"].append(st[np.maximum(L1-1, 0)][keep])
    P = pd.DataFrame({k: np.concatenate(v) for k, v in rows.items()})
    tm = P["q"].to_numpy() <= train_q_max
    pri = {s: fit_prior(g["L_k"], g["L_n"]) for s, g in P[tm].groupby("stratum")}
    out = P[["MINE_ID","q"]].copy()
    for w in ("L","A","B"):
        v = np.full(len(P), np.nan)
        for s, idx in P.groupby("stratum").indices.items():
            v[idx] = shrink(P[w+"_k"].to_numpy()[idx], P[w+"_n"].to_numpy()[idx], pri.get(s))
        out[w] = v*100
    out["R6_normal_level"] = out["L"]; out["R6_normal_drift"] = out["B"] - out["A"]
    g = out.groupby("q")
    for c in ("R6_normal_level","R6_normal_drift"):
        out[c] = (out[c]-g[c].transform("mean"))/g[c].transform("std").replace(0, np.nan)
    miss = (P["A_d"] < 2) | (P["B_d"] < 2)
    out.loc[miss.to_numpy(), "R6_normal_drift"] = 0.0
    out[["R6_normal_level","R6_normal_drift"]] = out[["R6_normal_level","R6_normal_drift"]].fillna(0.0)
    return out[["MINE_ID","q","R6_normal_level","R6_normal_drift"]]
