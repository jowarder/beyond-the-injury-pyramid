"""Positive control: inject the frozen-lexicon phrase "as usual" into a share pi of narratives written in a quarter
whose own origin (unit, q) has Y=1, pass through the frozen text pipeline (vocabulary, IDF, SVD and EB prior fit on
clean training data), refit B+T, and rerun 10 strict borrowed-text draws per dose.
usage: python run_pc.py WORKDIR"""
import sys, json, numpy as np, pandas as pd
from common import *; from text_features import TextPipeline
import build
W = sys.argv[1]; NJ = 4
out_path = f"{W}/pc_results.json"
R = pd.read_parquet(f"{W}/reports.parquet"); P = pd.read_parquet(f"{W}/panel.parquet")
B = [c for c in P.columns if c.startswith("B_")]
tp = TextPipeline().fit(R, P, build.TRAIN_LAST)
res0 = json.load(open(f"{W}/bt_results.json")); cB, cT = res0["cfg_B"], res0["cfg_BT"]
tr = (P.period == "train").to_numpy(); te = (P.period == "test").to_numpy()
y = P.Y.to_numpy().astype(int); yt = y[te]; units_te = P.loc[te, "unit"].to_numpy()
pb = fit_predict(P.loc[tr, B], y[tr], P.loc[te, B], cB, n_jobs=NJ); aB = ap(yt, pb)
yd = R[["unit", "q"]].merge(P[["unit", "q", "Y"]], on=["unit", "q"], how="left")["Y"].fillna(0).to_numpy()
k = match_keys(P); G = [k.groupby(c).ngroup().to_numpy() for c in STRICT]
out = {"auprc_B": aB, "share_reports_eligible_for_injection": float(yd.mean()), "levels": {}}
for pi in [0.01, 0.02, 0.05, 0.10, 0.25, 0.50]:
    rng = np.random.default_rng(SEED + int(pi*1000))
    flag = (yd == 1) & (rng.random(len(R)) < pi)
    R2 = R.copy(); R2.loc[flag, "narrative"] = R2.loc[flag, "narrative"] + " AS USUAL."
    T_df = tp.transform(R2, P); T = list(T_df.columns); df = pd.concat([P, T_df], axis=1)
    pt = fit_predict(df.loc[tr, B+T], y[tr], df.loc[te, B+T], cT, n_jobs=NJ)
    r = {"reports_injected": int(flag.sum()), "share_reports_injected": float(flag.mean()), "auprc_own": float(ap(yt, pt)),
         **boot_delta(yt, pb, pt, units_te, n=500)}
    Tv = df[T].to_numpy(); dd = []
    for j in range(10):
        src, _ = draw_donors(G, rng, len(df)); X = df[B+T].copy(); X[T] = Tv[src]
        dd.append(ap(yt, fit_predict(X.loc[tr], y[tr], X.loc[te], cT, seed=SEED+j, n_jobs=NJ)) - aB)
    r["donor_deltas"] = dd; r["donor_delta_mean"] = float(np.mean(dd))
    out["levels"][str(pi)] = r
    print(pi, {kk: v for kk, v in r.items() if kk != "donor_deltas"}, flush=True)
    json.dump(out, open(out_path, "w"), indent=1)
