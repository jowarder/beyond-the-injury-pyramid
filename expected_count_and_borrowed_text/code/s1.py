"""Study 1 (reporting-deficit) expected-count model sensitivity. Mirrors code/20_study2.py exactly for the
baseline and changes only the expectation model / pseudocount."""
import hashlib, json, sys, time, warnings, numpy as np, pandas as pd, statsmodels.api as sm
from fastglm import irls, cluster_se, nb_alpha_ml, nb_loglik
from patsy import dmatrix
warnings.filterwarnings("ignore")
D = "/mnt/user-data/uploads/08Dec2026_research_paper/"
MIN_HOURS = 10_000
CATS = ["B_cat_COAL_METAL_IND", "B_cat_CURRENT_MINE_TYPE", "B_cat_PRIMARY_CANVASS", "B_cat_STATE"]

def is_conf(m): return np.array([int(hashlib.sha256(("study2"+str(x)).encode()).hexdigest(),16)%2==1 for x in m])

def load():
    p = pd.read_parquet(D+"data/processed/panel.parquet")
    p["hours8"] = np.expm1(p["B_log_hours_w8"]); p = p[p["hours8"] >= MIN_HOURS].reset_index(drop=True)
    p["lh"] = np.log(p["hours8"]); p["le"] = np.log1p(p["B_employees_w8"]); p["lh2"], p["le2"] = p["lh"]**2, p["le"]**2
    p["lhpe"] = p["lh"] - p["le"]; p["lhpe2"] = p["lhpe"]**2           # log hours per employee
    p["minor"] = p["B_deg0304_w8"] + p["B_deg0506_w8"]
    p["prior_serious"] = (p["B_serious_w8"] > 0).astype(float)
    p["conf"] = is_conf(p["MINE_ID"])
    return p

def dummies(p, year=True):
    d = [pd.get_dummies(p[c].astype(str), prefix=c, drop_first=True, dtype=float) for c in CATS]
    if year: d.append(pd.get_dummies(p["year"].astype(str), prefix="yr", drop_first=True, dtype=float))
    return d

def design(p, cont, year=True):
    X = pd.concat([p[cont].astype(float), *dummies(p, year)], axis=1)
    return sm.add_constant(X, has_constant="add")

# ---- expectation-model specifications
SPLINE_KNOTS = {}
def exp_X(p, form):
    if form == "base":        return design(p, ["lh","le","lh2","le2"]), None
    if form == "loghours":    return design(p, ["lh"]), None
    if form == "lh_le_lin":   return design(p, ["lh","le"]), None
    if form == "offset":      return design(p, []), p["lh"].to_numpy()
    if form == "offset_hpe":  return design(p, ["lhpe","lhpe2"]), p["lh"].to_numpy()
    if form == "spline":
        if not SPLINE_KNOTS:
            for v in ("lh","le"):
                SPLINE_KNOTS[v] = (np.quantile(p[v], [.2,.4,.6,.8]).tolist(), float(p[v].min())-1, float(p[v].max())+1)
        S = []
        for v in ("lh","le"):
            kn, lo, hi = SPLINE_KNOTS[v]
            S.append(pd.DataFrame(np.asarray(dmatrix(f"cr(x, knots={kn}, lower_bound={lo}, upper_bound={hi}) - 1",
                                  {"x": np.clip(p[v].to_numpy(), lo, hi)})), index=p.index).add_prefix(v+"_s"))
        S.append((p["lh"]*p["le"]).rename("lhxle"))
        X = pd.concat([*S, *dummies(p)], axis=1)
        return sm.add_constant(X, has_constant="add"), None
    raise ValueError(form)

def fit_expected(disc, form, family):
    X, off = exp_X(disc, form)
    cols = list(X.columns); Xa = X.to_numpy(float); yv = disc["minor"].to_numpy(float)
    b = irls(Xa, yv, "poisson", off)
    mu = np.exp(Xa @ b + (0 if off is None else off))
    ll = float(np.sum(yv*np.log(np.where(mu>0,mu,1)) - mu))
    dev = 2*np.sum(np.where(yv>0, yv*np.log(np.where(yv>0,yv,1)/mu), 0) - (yv-mu))
    m0 = yv.mean(); dev0 = 2*np.sum(np.where(yv>0, yv*np.log(np.where(yv>0,yv,1)/m0), 0) - (yv-m0))
    info = {"pseudo_r2_deviance": float(1-dev/dev0), "pearson_dispersion": float(np.sum((yv-mu)**2/mu)/(len(yv)-Xa.shape[1])),
            "n_params": int(Xa.shape[1])}
    if family == "nb":
        a = 1.0
        for _ in range(8):
            a = nb_alpha_ml(yv, mu)
            b = irls(Xa, yv, "nb", off, alpha=a)
            mu = np.exp(Xa @ b + (0 if off is None else off))
        info.update({"nb_alpha": float(a)})
        return ("nb", b, cols), info
    return ("pois", b, cols), info

def predict(model, p, form, carry_year=None):
    _, b, cols = model
    X, off = exp_X(p, form)
    X = X.reindex(columns=cols, fill_value=0.0)
    if carry_year is not None:   # apply the last training-year effect to later-period rows
        X[[c for c in cols if c.startswith("yr_")]] = 0.0
        X[f"yr_{carry_year}"] = 1.0
    X = X.to_numpy(float)
    eta = X @ b + (0 if off is None else off)
    return np.exp(eta)

class _M: pass
def logit(p, extra, y="Y"):
    X = design(p, ["lh","le","lh2","le2", *extra])
    X = X[X.columns[(X != 0).any() | (X.columns == "const")]]
    yv = p[y].to_numpy(float)
    dummy = [c for c in X.columns if c.startswith(tuple(CATS)+("yr_",))]
    X = X.drop(columns=[c for c in dummy if yv[X[c].to_numpy()==1].sum()==0])
    Xa = X.to_numpy(float); b = irls(Xa, yv, "binomial"); se = cluster_se(Xa, yv, b, p["MINE_ID"].to_numpy())
    m = _M(); m.params = pd.Series(b, index=X.columns); m.bse = pd.Series(se, index=X.columns)
    from scipy.stats import norm
    m.pvalues = pd.Series(2*norm.sf(np.abs(b/se)), index=X.columns)
    return m

def orr(m, n):
    b, se = m.params[n], m.bse[n]
    return {"or": float(np.exp(b)), "lo": float(np.exp(b-1.96*se)), "hi": float(np.exp(b+1.96*se)), "p": float(m.pvalues[n])}

def evaluate(p, E, pc, mu, sd, cuts, fatal=False):
    p = p.copy(); p["rdi_raw"] = np.log((E+pc)/(p["minor"]+pc)); p["RDI"] = (p["rdi_raw"]-mu)/sd
    o = {"n": int(len(p)), "events": int(p.Y.sum()), "H1": orr(logit(p, ["RDI","prior_serious"]), "RDI")}
    p["Qs"] = np.digitize(p["rdi_raw"], cuts)
    for k in range(1,5): p[f"Q{k+1}"] = (p.Qs==k).astype(float)
    m2 = logit(p, ["Q2","Q3","Q4","Q5","prior_serious"])
    o["quintiles"] = [1.0] + [orr(m2, f"Q{k}")["or"] for k in range(2,6)]
    o["quintile_ci"] = [[1.0,1.0]] + [[orr(m2,f"Q{k}")["lo"], orr(m2,f"Q{k}")["hi"]] for k in range(2,6)]
    o["trend"] = orr(logit(p.assign(Qscore=p.Qs.astype(float)), ["Qscore","prior_serious"]), "Qscore")
    o["n_by_quintile"] = [int((p.Qs==k).sum()) for k in range(5)]
    if fatal: o["fatal"] = orr(logit(p, ["RDI","prior_serious"], y="Y_fatal"), "RDI")
    return o, p["RDI"].to_numpy()

SPECS = [  # name, form, family, pseudocount
    ("Poisson, baseline exposure, pc 0.5 (paper)", "base", "pois", 0.5),
    ("Pseudocount 0.1", "base", "pois", 0.1),
    ("Pseudocount 0.25", "base", "pois", 0.25),
    ("Pseudocount 1.0", "base", "pois", 1.0),
    ("Pseudocount 2.0", "base", "pois", 2.0),
    ("Negative binomial (NB2), pc 0.5", "base", "nb", 0.5),
    ("Negative binomial (NB2), pc 1.0", "base", "nb", 1.0),
    ("Exposure: log hours only", "loghours", "pois", 0.5),
    ("Exposure: log hours + log employees (linear)", "lh_le_lin", "pois", 0.5),
    ("Exposure: hours as offset (rate model)", "offset", "pois", 0.5),
    ("Exposure: hours offset + hours per employee", "offset_hpe", "pois", 0.5),
    ("Exposure: splines in log hours and log employees + interaction", "spline", "pois", 0.5),
    ("NB2 + splines", "spline", "nb", 0.5),
]

if __name__ == "__main__":
    t0 = time.time()
    P = load()
    train = P[P.period=="train"].reset_index(drop=True); later = P[P.period=="holdout"].reset_index(drop=True)
    disc = train[~train.conf].reset_index(drop=True); conf = train[train.conf].reset_index(drop=True)
    print("disc", len(disc), "conf", len(conf), conf.Y.sum(), "later", len(later), later.Y.sum(), later.MINE_ID.nunique(),
          "share minor==0 conf", float((conf.minor==0).mean()), flush=True)
    only = sys.argv[1:] 
    import os
    prev = json.load(open("s1_results.json")) if os.path.exists("s1_results.json") else {}
    prev = prev.get("results", prev)
    res, models, rdis = dict(prev), {}, {}
    for name, form, fam, pc in SPECS:
        if only and not any(o in name for o in only): continue
        if name in prev: continue
        key = (form, fam)
        if key not in models:
            models[key] = fit_expected(disc, form, fam)
        model, info = models[key]
        Ed = predict(model, disc, form)
        rd = np.log((Ed+pc)/(disc["minor"]+pc)); mu, sd = float(rd.mean()), float(rd.std()); cuts = np.quantile(rd,[.2,.4,.6,.8])
        r = {"form": form, "family": fam, "pseudocount": pc, "expected_model": info}
        r["confirmation"], rc = evaluate(conf, predict(model, conf, form), pc, mu, sd, cuts, fatal=True)
        r["later"], rl = evaluate(later, predict(model, later, form), pc, mu, sd, cuts)
        r["later_year2022"], _ = evaluate(later, predict(model, later, form, carry_year=2022), pc, mu, sd, cuts)
        rdis[name] = (rc, rl)
        res[name] = r
        print(f"[{time.time()-t0:.0f}s] {name}: conf OR {r['confirmation']['H1']['or']:.3f} ({r['confirmation']['H1']['lo']:.3f}-{r['confirmation']['H1']['hi']:.3f}) "
              f"Q {np.round(r['confirmation']['quintiles'],2)} | later OR {r['later']['H1']['or']:.3f} ({r['later']['H1']['lo']:.3f}-{r['later']['H1']['hi']:.3f}) Q {np.round(r['later']['quintiles'],2)} | later-2022 OR {r['later_year2022']['H1']['or']:.3f} Q {np.round(r['later_year2022']['quintiles'],2)}", flush=True)
        json.dump(res, open("s1_results" + ("_partial" if only else "") + ".json","w"), indent=1)
    if not rdis: sys.exit()
    base = list(rdis)[0]
    corr = {n: {"conf": float(np.corrcoef(rdis[base][0], v[0])[0,1]), "later": float(np.corrcoef(rdis[base][1], v[1])[0,1])} for n, v in rdis.items()}
    json.dump({"results": res, "rdi_corr_with_paper": corr}, open("s1_results" + ("_partial" if only else "") + ".json","w"), indent=1)
