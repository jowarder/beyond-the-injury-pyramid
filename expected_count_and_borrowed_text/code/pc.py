"""Positive control: inject a synthetic warning phrase ("as usual", a frozen R6 normalization-lexicon term)
into narratives written in quarters whose own origin precedes a serious injury (Y=1), at rate pi.
The phrase passes through the frozen R6 pooling/shrinkage/standardization pipeline (re-implemented in r6.py,
verified identical to text_R.parquet). Then the paper's B vs B+T comparison and the borrowed-text control are rerun."""
import json, sys, numpy as np, pandas as pd
from common import *; from donors import *; from r6 import load_docs, r6_features, D as RD
NJ = 3
OUTF = "pc_results_low.json" if any(float(a) < 0.05 for a in sys.argv[1:]) else "pc_results.json"
df = load(True); B, T = blocks(df)
panel = pd.read_parquet(RD+"panel.parquet", columns=["MINE_ID","q","period","Y"])
tq = int(panel.loc[panel.period=="train","q"].max())
df = df[df.eligible_primary==1].reset_index(drop=True)
tr = (df.period=="train").to_numpy(); te = (df.period=="holdout").to_numpy(); y = df.Y.to_numpy(); yt = y[te]
mines_te = df.loc[te,"MINE_ID"].to_numpy()
cB, cT = best_cfg("B"), best_cfg("B+T")
pb = lgb_fit_predict(df.loc[tr,B], y[tr], df.loc[te,B], cB, n_jobs=NJ); aB = ap(yt,pb)
docs = load_docs()
yd = docs.merge(panel[["MINE_ID","q","Y"]], on=["MINE_ID","q"], how="left")["Y"].fillna(0).to_numpy()
origins = panel[["MINE_ID","q"]].drop_duplicates()
k = match_keys(df)
G_strict = [k.groupby(c).ngroup().to_numpy() for c in (["q","state","commodity","size","ug","contr"], ["q","state","commodity","size"],
                                                       ["q","commodity","size","ug"], ["q","commodity","size"])]
out = {"auprc_B": aB, "share_docs_eligible_for_injection": float(yd.mean()), "levels": {}}
for pi in [float(x) for x in sys.argv[1:]] or [0.05, 0.1, 0.25, 0.5]:
    rng = np.random.default_rng(SEED + int(pi*1000))
    flag = (yd == 1) & (rng.random(len(docs)) < pi)
    d2 = docs.copy(); d2["n_normal"] = d2["n_normal"] + flag; d2["n_tokens"] = d2["n_tokens"] + 2*flag
    f = r6_features(d2, origins, tq)
    X = df[["MINE_ID","q"]].merge(f, on=["MINE_ID","q"], how="left")
    dfi = df.copy(); dfi["R6_normal_level"] = X["R6_normal_level"].fillna(0).to_numpy(); dfi["R6_normal_drift"] = X["R6_normal_drift"].fillna(0).to_numpy()
    pt = lgb_fit_predict(dfi.loc[tr,B+T], y[tr], dfi.loc[te,B+T], cT, n_jobs=NJ)
    r = {"docs_injected": int(flag.sum()), "share_docs_injected": float(flag.mean()),
         "auprc_own_injected": float(ap(yt,pt)), "delta": float(ap(yt,pt)-aB), "auroc_own_injected": float(auc(yt,pt)),
         **boot_delta(yt, pb, pt, mines_te, n=500)}
    Tv = dfi[T].to_numpy(); dd = []
    for j in range(10):
        src, _ = draw_donors(G_strict, rng, len(dfi))
        Xd = dfi[B+T].copy(); Xd[T] = Tv[src]
        dd.append(ap(yt, lgb_fit_predict(Xd.loc[tr], y[tr], Xd.loc[te], cT, seed=SEED+j, n_jobs=NJ)) - aB)
    r["donor_deltas"] = dd; r["donor_delta_mean"] = float(np.mean(dd))
    out["levels"][str(pi)] = r
    print(pi, {kk: (round(v,4) if isinstance(v,float) else v) for kk, v in r.items() if kk!="donor_deltas"}, flush=True)
    json.dump(out, open(OUTF,"w"), indent=1)
