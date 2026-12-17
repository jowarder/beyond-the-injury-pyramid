"""Supplementary contrast: text-only model (T alone, no structured block) with own vs strict-donor text.
Shows how a narratives-only model can look predictive while matched donors' text predicts as well.
usage: python run_textonly.py WORKDIR N_DRAWS"""
import sys, json, numpy as np, pandas as pd
from common import *
W = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 200; NJ = 4
df = pd.read_parquet(f"{W}/analysis_frame.parquet"); P = pd.read_parquet(f"{W}/panel.parquet")
df = df.join(P[["rrclass", "stateabbr", "w8_n"]])
T = [c for c in df.columns if c.startswith("T_")]
res0 = json.load(open(f"{W}/bt_results.json")); cT = res0["cfg_BT"]
tr = (df.period == "train").to_numpy(); te = (df.period == "test").to_numpy(); y = df.Y.to_numpy().astype(int); yt = y[te]
po = fit_predict(df.loc[tr, T], y[tr], df.loc[te, T], cT, n_jobs=NJ)
out = {"prevalence_test": float(yt.mean()), "auprc_textonly_own": ap(yt, po), "auroc_textonly_own": auc(yt, po)}
k = match_keys(df); G = [k.groupby(c).ngroup().to_numpy() for c in STRICT]; rng = np.random.default_rng(SEED+7)
Tv = df[T].to_numpy(); a = []; Pd = []
for r in range(N):
    src, _ = draw_donors(G, rng, len(df)); X = pd.DataFrame(Tv[src], columns=T)
    p = fit_predict(X[tr], y[tr], X[te], cT, seed=SEED+r, n_jobs=NJ); a.append(ap(yt, p))
    if r < 50: Pd.append(p)
out.update(auprc_textonly_donor=a, donor_mean=float(np.mean(a)), donor_q025=float(np.quantile(a, .025)), donor_q975=float(np.quantile(a, .975)),
           share_donor_ge_own=float((np.array(a) >= out["auprc_textonly_own"]).mean()),
           own_minus_donor_clustered=boot_delta(yt, np.mean(Pd, 0), po, df.loc[te, "unit"].to_numpy()))
json.dump(out, open(f"{W}/textonly_results.json", "w"), indent=1)
print({k: v for k, v in out.items() if k != "auprc_textonly_donor"})
