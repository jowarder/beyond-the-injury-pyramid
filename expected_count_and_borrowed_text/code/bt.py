"""Borrowed-text negative control, repeated draws."""
import sys, json, time, numpy as np, pandas as pd
from common import *; from donors import *
N = int(sys.argv[1]) if len(sys.argv) > 1 else 500
NJ = 3
df = load(True); B, T = blocks(df)
df = df[df.eligible_primary==1].reset_index(drop=True)
tr = (df.period=="train").to_numpy(); te = (df.period=="holdout").to_numpy(); y = df.Y.to_numpy(); yt = y[te]
cB, cT = best_cfg("B"), best_cfg("B+T")
k = match_keys(df)
G_orig = [df.groupby(["B_cat_STATE","B_cat_COAL_METAL_IND","q"], observed=True).ngroup().to_numpy(),
          df.groupby(["B_cat_COAL_METAL_IND","q"], observed=True).ngroup().to_numpy()]
G_strict = [k.groupby(c).ngroup().to_numpy() for c in (["q","state","commodity","size","ug","contr"], ["q","state","commodity","size"],
                                                       ["q","commodity","size","ug"], ["q","commodity","size"])]
out = {"n_train": int(tr.sum()), "n_holdout": int(te.sum()), "events": int(yt.sum())}
Xte_own = df.loc[te, B+T]
pb = lgb_fit_predict(df.loc[tr,B], y[tr], df.loc[te,B], cB, n_jobs=NJ)
pt = lgb_fit_predict(df.loc[tr,B+T], y[tr], Xte_own, cT, n_jobs=NJ)
out["auprc_B"], out["auprc_own"] = ap(yt,pb), ap(yt,pt)
print(out, flush=True)
preds = {}
# 1) seed variance of own-text and baseline models
S = 20
sb, st = [], []
for s in range(S):
    sb.append(ap(yt, lgb_fit_predict(df.loc[tr,B], y[tr], df.loc[te,B], cB, seed=SEED+1000+s, n_jobs=NJ)))
    st.append(ap(yt, lgb_fit_predict(df.loc[tr,B+T], y[tr], Xte_own, cT, seed=SEED+1000+s, n_jobs=NJ)))
out["seed_auprc_B"], out["seed_auprc_own"] = sb, st
print("seeds done", np.mean(st)-np.mean(sb), flush=True)
# 2) repeated donor draws, refit (as in the paper's H4, but self-matches excluded)
Tv = df[T].to_numpy()
for name, G in (("strict_keys", G_strict), ("orig_keys", G_orig)):
    rng = np.random.default_rng(SEED + (1 if name=="orig_keys" else 2))
    res = {"auprc": [], "auroc": [], "level_share": None, "self_share": []}
    P = np.zeros((N, te.sum()), dtype=np.float32); lv = []
    t0 = time.time()
    for r in range(N):
        src, level = draw_donors(G, rng, len(df))
        lv.append(np.bincount(level+1, minlength=len(G)+1))
        res["self_share"].append(float((src == np.arange(len(df))).mean()))
        X = df[B+T].copy(); X[T] = Tv[src]
        p = lgb_fit_predict(X.loc[tr], y[tr], X.loc[te], cT, seed=SEED + r, n_jobs=NJ)
        P[r] = p; res["auprc"].append(ap(yt,p)); res["auroc"].append(auc(yt,p))
        if r % 50 == 0 or r == N-1:
            print(name, r, round(time.time()-t0), np.mean(res["auprc"]) - out["auprc_B"], flush=True)
            out[name] = res; json.dump(out, open("bt_results.json","w")); np.save(f"pred_{name}.npy", P[:r+1])
    res["level_share"] = (np.sum(lv,0)/np.sum(lv)).tolist()
    res["donor_same_quarter_check"] = bool((df["q"].to_numpy()[src] == df["q"].to_numpy()).all())
    out[name] = res; np.save(f"pred_{name}.npy", P)
    json.dump(out, open("bt_results.json","w"))
# 3) test-time swap only (model trained on own text; holdout text replaced by donors), strict keys
rng = np.random.default_rng(SEED + 3)
from lightgbm import train, Dataset
p = dict(objective="binary", verbose=-1, seed=SEED, deterministic=True, n_jobs=NJ, **cT); n = p.pop("n_estimators")
m = train(p, Dataset(df.loc[tr,B+T], y[tr]), num_boost_round=n)
sw = []
for r in range(N):
    src, _ = draw_donors(G_strict, rng, len(df))
    X = df.loc[te, B+T].copy(); X[T] = Tv[src[te]]
    sw.append(ap(yt, m.predict(X)))
out["testtime_swap_strict"] = sw
np.save("pred_own.npy", pt); np.save("pred_B.npy", pb); np.save("y_te.npy", yt); np.save("mines_te.npy", df.loc[te,"MINE_ID"].to_numpy())
json.dump(out, open("bt_results.json","w"))
print("done", flush=True)
