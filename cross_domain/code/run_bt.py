"""Borrowed-text diagnostic on FRA: own text vs B vs donor text (repeated draws) + positive control.
usage: python run_bt.py WORKDIR N_DRAWS"""
import sys, json, time, numpy as np, pandas as pd
from common import *; from text_features import TextPipeline
import build
W = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 500
NJ = 4
R = pd.read_parquet(f"{W}/reports.parquet"); P = pd.read_parquet(f"{W}/panel.parquet")
B = [c for c in P.columns if c.startswith("B_")]
tp = TextPipeline().fit(R, P, build.TRAIN_LAST); T_df = tp.transform(R, P); T = list(T_df.columns)
df = pd.concat([P, T_df], axis=1)
tr = (df.period == "train").to_numpy(); te = (df.period == "test").to_numpy()
y = df.Y.to_numpy().astype(int); yt = y[te]; q = df.q.to_numpy(); units_te = df.loc[te, "unit"].to_numpy()
VAL_FIRST = 2018*4
cB, scB = select_cfg(df.loc[tr, B].reset_index(drop=True), y[tr], q[tr], VAL_FIRST, NJ)
cT, scT = select_cfg(df.loc[tr, B+T].reset_index(drop=True), y[tr], q[tr], VAL_FIRST, NJ)
out = {"n_reports": len(R), "n_train": int(tr.sum()), "n_test": int(te.sum()), "events_train": int(y[tr].sum()),
       "events_test": int(yt.sum()), "units_test": int(len(set(units_te))), "prevalence_test": float(yt.mean()),
       "cfg_B": cB, "cfg_BT": cT, "n_B": len(B), "n_T": len(T)}
pb = fit_predict(df.loc[tr, B], y[tr], df.loc[te, B], cB, n_jobs=NJ)
pt = fit_predict(df.loc[tr, B+T], y[tr], df.loc[te, B+T], cT, n_jobs=NJ)
out.update(auprc_B=ap(yt, pb), auprc_own=ap(yt, pt), auroc_B=auc(yt, pb), auroc_own=auc(yt, pt), own_delta=ap(yt, pt)-ap(yt, pb))
out["own_vs_B_clustered"] = boot_delta(yt, pb, pt, units_te)
print({k: v for k, v in out.items() if not isinstance(v, dict)}, flush=True)
# seed variance
sb, st = [], []
for s in range(20):
    sb.append(ap(yt, fit_predict(df.loc[tr, B], y[tr], df.loc[te, B], cB, seed=SEED+1000+s, n_jobs=NJ)))
    st.append(ap(yt, fit_predict(df.loc[tr, B+T], y[tr], df.loc[te, B+T], cT, seed=SEED+1000+s, n_jobs=NJ)))
out.update(seed_auprc_B=sb, seed_auprc_own=st, seed_mean_delta=float(np.mean(st)-np.mean(sb)), seed_sd_own=float(np.std(st)))
# donor draws (refit on donor text in train and test)
k = match_keys(df); Tv = df[T].to_numpy()
for name, keys in (("strict_keys", STRICT), ("coarse_keys", COARSE)):
    G = [k.groupby(c).ngroup().to_numpy() for c in keys]
    rng = np.random.default_rng(SEED + (1 if name == "coarse_keys" else 2))
    res = {"auprc": [], "auroc": []}; lv = []; selfs = []; sameq = True; Pd = []; t0 = time.time()
    for r in range(N):
        src, level = draw_donors(G, rng, len(df)); lv.append(np.bincount(level+1, minlength=len(G)+1))
        selfs.append(float((src == np.arange(len(df))).mean())); sameq &= bool((q[src] == q).all())
        X = df[B+T].copy(); X[T] = Tv[src]
        p = fit_predict(X.loc[tr], y[tr], X.loc[te], cT, seed=SEED+r, n_jobs=NJ)
        res["auprc"].append(ap(yt, p)); res["auroc"].append(auc(yt, p))
        if r < 50: Pd.append(p)
        if r % 100 == 0: print(name, r, round(time.time()-t0), np.mean(res["auprc"]) - out["auprc_B"], flush=True)
    d = np.array(res["auprc"]) - out["auprc_B"]
    res.update(deltas=d.tolist(), mean=float(d.mean()), q025=float(np.quantile(d, .025)), q975=float(np.quantile(d, .975)),
               share_draws_ge_own=float((d >= out["own_delta"]).mean()), level_share=(np.sum(lv, 0)/np.sum(lv)).tolist(),
               max_self_share=max(selfs), same_quarter=sameq)
    if name == "strict_keys":
        pdm = np.mean(Pd, 0); out["own_minus_donor_clustered"] = boot_delta(yt, pdm, pt, units_te)
        np.save(f"{W}/pred_donor_mean50.npy", pdm)
    out[name] = res
    json.dump(out, open(f"{W}/bt_results.json", "w"), indent=1)
# test-time swap only
m = lgb.LGBMClassifier(objective="binary", random_state=SEED, n_jobs=NJ, verbose=-1, deterministic=True, **cT).fit(df.loc[tr, B+T], y[tr])
G = [k.groupby(c).ngroup().to_numpy() for c in STRICT]; rng = np.random.default_rng(SEED+3); sw = []
for r in range(N):
    src, _ = draw_donors(G, rng, len(df)); X = df.loc[te, B+T].copy(); X[T] = Tv[src[te]]
    sw.append(ap(yt, m.predict_proba(X)[:, 1]) - out["auprc_B"])
out["testtime_swap_strict"] = {"mean": float(np.mean(sw)), "q025": float(np.quantile(sw, .025)), "q975": float(np.quantile(sw, .975))}
np.save(f"{W}/pred_B.npy", pb); np.save(f"{W}/pred_own.npy", pt); np.save(f"{W}/y_te.npy", yt)
df[["unit", "q", "period", "Y"] + B + T].to_parquet(f"{W}/analysis_frame.parquet")
json.dump(out, open(f"{W}/bt_results.json", "w"), indent=1)
print("done", out["strict_keys"]["mean"], out["coarse_keys"]["mean"], out["testtime_swap_strict"], flush=True)
