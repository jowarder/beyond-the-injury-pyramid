import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
SEED = 20261217
GRID = [dict(num_leaves=l, learning_rate=0.03, n_estimators=n, min_child_samples=m, subsample=0.8, subsample_freq=1,
             colsample_bytree=0.8, reg_lambda=1.0) for l in (7, 15) for n in (200, 500) for m in (20, 60)]

def fit_predict(Xtr, ytr, Xte, cfg, seed=SEED, n_jobs=4):
    m = lgb.LGBMClassifier(objective="binary", random_state=seed, n_jobs=n_jobs, verbose=-1, deterministic=True, **cfg)
    return m.fit(Xtr, ytr).predict_proba(Xte)[:, 1]

def select_cfg(X, y, q, val_first, n_jobs=4):
    """Pick a config by AUPRC on a within-training temporal validation split (origins >= val_first; fit on origins
    whose outcome window ends before val_first, i.e. q <= val_first-5). Test data are never used."""
    tr, va = q <= val_first-5, q >= val_first
    sc = [ap(y[va], fit_predict(X[tr], y[tr], X[va], c, n_jobs=n_jobs)) for c in GRID]
    return GRID[int(np.argmax(sc))], sc

def boot_delta(y, p0, p1, cl, n=1000, seed=SEED):
    """Unit-clustered bootstrap of AUPRC(p1)-AUPRC(p0)."""
    rng = np.random.default_rng(seed); u, inv = np.unique(cl, return_inverse=True)
    idx = [np.flatnonzero(inv == k) for k in range(len(u))]; d = []
    for _ in range(n):
        s = np.concatenate([idx[k] for k in rng.integers(0, len(u), len(u))])
        if y[s].min() == y[s].max(): continue
        d.append(ap(y[s], p1[s]) - ap(y[s], p0[s]))
    d = np.array(d); pt = ap(y, p1) - ap(y, p0)
    return {"point": float(pt), "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
            "p_one_sided_le0": float((np.sum(d <= 0)+1)/(len(d)+1))}

def match_keys(P):
    """Point-in-time donor matching variables, all from the predictor window t-7..t."""
    k = pd.DataFrame(index=P.index)
    k["q"] = P["q"].to_numpy()
    k["cls"] = P["rrclass"].astype(str).to_numpy()
    k["state"] = P["stateabbr"].astype(str).to_numpy()
    k["size"] = P.groupby(["q", "rrclass"])["w8_n"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False)
                                                               if len(s) >= 3 else 0).astype(int)
    k["yard"] = (P["B_share_yard"] > 0.5).astype(int)
    return k

def draw_donors(groups_list, rng, n):
    """Each row gets a random OTHER row from its finest group with >=2 members (same as the MSHA code)."""
    src = np.full(n, -1); level = np.full(n, -1)
    for L, g in enumerate(groups_list):
        todo = np.flatnonzero(src < 0)
        if len(todo) == 0: break
        order = np.lexsort((np.arange(n), g)); gs = g[order]
        starts = np.flatnonzero(np.r_[True, gs[1:] != gs[:-1]]); sizes = np.diff(np.r_[starts, n])
        gid_start = dict(zip(gs[starts], starts)); gid_size = dict(zip(gs[starts], sizes))
        pos = np.empty(n, dtype=np.int64); pos[order] = np.arange(n)
        st = np.array([gid_start[x] for x in g[todo]]); sz = np.array([gid_size[x] for x in g[todo]])
        ok = sz >= 2; t = todo[ok]; st = st[ok]; sz = sz[ok]
        own = pos[t] - st; r = rng.integers(0, sz - 1); r = r + (r >= own)
        src[t] = order[st + r]; level[t] = L
    left = src < 0; src[left] = np.arange(n)[left]
    return src, level

STRICT = (["q", "cls", "state", "size", "yard"], ["q", "cls", "state", "size"], ["q", "cls", "size", "yard"],
          ["q", "cls", "size"], ["q", "size"], ["q"])
COARSE = (["q", "cls", "state"], ["q", "cls"], ["q"])   # analog of the paper's original state x sector x quarter keys
