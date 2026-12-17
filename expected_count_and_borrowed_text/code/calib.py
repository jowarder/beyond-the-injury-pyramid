"""Calibration of the expected-count (minor injury) model by mine size quartile, period and expected-count decile."""
import json, numpy as np, pandas as pd
import s1
P = s1.load()
train = P[P.period=="train"].reset_index(drop=True); later = P[P.period=="holdout"].reset_index(drop=True)
disc = train[~train.conf].reset_index(drop=True); conf = train[train.conf].reset_index(drop=True)
hq = np.quantile(disc["hours8"], [.25,.5,.75])
rng = np.random.default_rng(1)

def oe(df, E, by):
    d = pd.DataFrame({"g": by, "O": df["minor"].to_numpy(float), "E": E, "m": df["MINE_ID"].to_numpy()})
    out = {}
    for g, s in d.groupby("g"):
        ms = s.groupby("m")[["O","E"]].sum().to_numpy(); n = len(ms)
        bs = [ms[i].sum(0) for i in (rng.integers(0, n, n) for _ in range(200))]
        r = np.array([b[0]/b[1] for b in bs])
        out[str(g)] = {"n": int(len(s)), "O": float(s.O.sum()), "E": float(s.E.sum()), "O_over_E": float(s.O.sum()/s.E.sum()),
                       "ci95": [float(np.quantile(r,.025)), float(np.quantile(r,.975))]}
    return out

def slope(df, E):
    from fastglm import irls
    X = np.c_[np.ones(len(E)), np.log(E)]
    return float(irls(X, df["minor"].to_numpy(float), "poisson")[1])

def period(df):
    y = df["year"].to_numpy()
    return np.where(y <= 2011, "1_2001-2011", np.where(y <= 2022, "2_2012-2022", "3_later_2023-2024"))

res = {"hours_quartile_cuts": hq.tolist()}
for fam in ("pois", "nb"):
    model, info = s1.fit_expected(disc, "base", fam)
    r = {"fit": info}
    for nm, d in (("discovery", disc), ("confirmation", conf), ("later", later)):
        E = s1.predict(model, d, "base")
        r[nm] = {"overall_O_over_E": float(d["minor"].sum()/E.sum()), "calibration_slope": slope(d, E),
                 "by_size_quartile": oe(d, E, np.digitize(d["hours8"], hq) + 1),
                 "by_expected_decile": oe(d, E, np.digitize(E, np.quantile(s1.predict(model, disc, "base"), np.arange(.1,1,.1))) + 1)}
        if nm != "later": r[nm]["by_period"] = oe(d, E, period(d))
    # later period with the last training-year effect (2022) carried forward instead of the 2001 reference
    E2 = s1.predict(model, later, "base", carry_year=2022)
    r["later_year2022"] = {"overall_O_over_E": float(later["minor"].sum()/E2.sum()), "calibration_slope": slope(later, E2),
                           "by_size_quartile": oe(later, E2, np.digitize(later["hours8"], hq) + 1)}
    res[fam] = r
    print(fam, json.dumps({k: (v["overall_O_over_E"], v["calibration_slope"]) for k, v in r.items() if k != "fit"}), info, flush=True)
    json.dump(res, open("calib_results.json","w"), indent=1)
