"""Study 2: minor-injury reporting deficit (prereg/STUDY2_PLAN.md, tag study2-plan).

  python code/20_study2.py discovery     discovery mines only
  python code/20_study2.py confirmation  ONE run on confirmation mines (requires tag study2-frozen)
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402

spec = importlib.util.spec_from_file_location("an", ROOT / "code" / "10_analysis.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

SEED = 20261208
MIN_HOURS = 10_000
CATS = ["B_cat_COAL_METAL_IND", "B_cat_CURRENT_MINE_TYPE", "B_cat_PRIMARY_CANVASS", "B_cat_STATE"]
ENF = ["B_inspections_w8", "B_insp_hours_w8", "B_violations_w8", "B_ss_w8", "B_orders_w8", "B_s104b_w8",
       "B_s104d_w8", "B_o107a_w8", "B_deg00_w8"]
SPLINE = False  # discovery may switch the exposure form (logged)


def is_conf(mine_ids: pd.Series) -> np.ndarray:
    return np.array([int(hashlib.sha256(("study2" + str(m)).encode()).hexdigest(), 16) % 2 == 1 for m in mine_ids])


def load():
    p = loader.read_parquet("data/processed/panel.parquet", note="20_study2")
    p = p[p["period"] == "train"].copy()
    p["hours8"] = np.expm1(p["B_log_hours_w8"])
    p = p[p["hours8"] >= MIN_HOURS].reset_index(drop=True)
    p["lh"] = np.log(p["hours8"])
    p["le"] = np.log1p(p["B_employees_w8"])
    p["lh2"], p["le2"] = p["lh"] ** 2, p["le"] ** 2
    p["minor"] = p["B_deg0304_w8"] + p["B_deg0506_w8"]
    p["prior_serious"] = (p["B_serious_w8"] > 0).astype(float)
    for c in ENF:
        p["log_" + c] = np.log1p(p[c].clip(lower=0))
    p["conf"] = is_conf(p["MINE_ID"])
    return p


def design(p, extra=(), cats=CATS, year=True):
    X = p[["lh", "le", "lh2", "le2", *extra]].astype(float)
    dummies = [pd.get_dummies(p[c].astype(str), prefix=c, drop_first=True, dtype=float) for c in cats]
    if year:
        dummies.append(pd.get_dummies(p["year"].astype(str), prefix="yr", drop_first=True, dtype=float))
    X = pd.concat([X, *dummies], axis=1)
    return sm.add_constant(X, has_constant="add")


def fit_expected(disc, count="minor"):
    X = design(disc)
    m = sm.GLM(disc[count].to_numpy(float), X, family=sm.families.Poisson()).fit(maxiter=100)
    return m, list(X.columns)


def predict_expected(m, cols, p):
    X = design(p).reindex(columns=cols, fill_value=0.0)
    return m.predict(X)


def logit(p, cols_extra, y="Y"):
    X = design(p, extra=cols_extra)
    keep = X.columns[(X != 0).any() | (X.columns == "const")]
    X = X[keep]
    # convergence handling (discovery log, item 3): drop category dummies with no outcome events
    yv = p[y].to_numpy(float)
    dummy = [c for c in X.columns if c.startswith(tuple(CATS) + ("yr_",))]
    X = X.drop(columns=[c for c in dummy if yv[X[c].to_numpy() == 1].sum() == 0])
    m = sm.GLM(p[y].to_numpy(float), X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(p["MINE_ID"])[0]}, maxiter=100)
    return m


def or_row(m, name):
    b, se = m.params[name], m.bse[name]
    return {"or": float(np.exp(b)), "ci95": [float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))],
            "p": float(m.pvalues[name]), "beta": float(b), "se": float(se)}


def analyse(p, mE, colsE, mu, sd, cuts, mE00=None, cols00=None, mu00=None, sd00=None, do_h4=True):
    out = {"n": int(len(p)), "mines": int(p["MINE_ID"].nunique()), "events": int(p["Y"].sum()),
           "base_rate": float(p["Y"].mean())}
    p = p.copy()
    p["E"] = predict_expected(mE, colsE, p)
    p["rdi_raw"] = np.log((p["E"] + 0.5) / (p["minor"] + 0.5))
    p["RDI"] = (p["rdi_raw"] - mu) / sd
    out["rdi_corr_with_observed_rate"] = float(np.corrcoef(p["RDI"], np.log((p["minor"] + 0.5) / p["hours8"]))[0, 1])
    # H1
    m1 = logit(p, ["RDI", "prior_serious"])
    out["H1"] = or_row(m1, "RDI")
    # H2 quintiles
    p["Qs"] = np.digitize(p["rdi_raw"], cuts)  # 0..4
    for k in range(1, 5):
        p[f"Q{k+1}"] = (p["Qs"] == k).astype(float)
    m2 = logit(p, ["Q2", "Q3", "Q4", "Q5", "prior_serious"])
    m2t = logit(p.assign(Qscore=p["Qs"].astype(float)), ["Qscore", "prior_serious"])
    out["H2"] = {"Q_vs_Q1": {f"Q{k}": or_row(m2, f"Q{k}") for k in range(2, 6)},
                 "trend": or_row(m2t, "Qscore"),
                 "raw_rate_by_quintile": [float(p.loc[p["Qs"] == k, "Y"].mean()) for k in range(5)],
                 "n_by_quintile": [int((p["Qs"] == k).sum()) for k in range(5)]}
    q = out["H2"]["Q_vs_Q1"]
    out["H2"]["monotone_point_estimates"] = bool(all(q[f"Q{k}"]["or"] <= q[f"Q{k+1}"]["or"] for k in range(2, 5)) and q["Q2"]["or"] >= 1)
    # H3
    m3 = logit(p, ["RDI", "prior_serious", *["log_" + c for c in ENF], "B_log_penalty_w8"])
    out["H3"] = or_row(m3, "RDI")
    # robustness
    rob = {}
    for lab, cond in (("coal", p["B_cat_COAL_METAL_IND"].astype(str).str.upper().str.startswith("C")),
                      ("metal_nonmetal", ~p["B_cat_COAL_METAL_IND"].astype(str).str.upper().str.startswith("C"))):
        s = p[cond.to_numpy()]
        rob[lab] = or_row(logit(s, ["RDI", "prior_serious"]), "RDI") | {"n": int(len(s)), "events": int(s["Y"].sum())}
    if mE00 is not None:
        p["E00"] = predict_expected(mE00, cols00, p)
        p["NMD"] = (np.log((p["E00"] + 0.5) / (p["B_deg00_w8"] + 0.5)) - mu00) / sd00
        rob["near_miss_deficit"] = or_row(logit(p, ["NMD", "prior_serious"]), "NMD")
    rob["fatal_outcome"] = or_row(logit(p, ["RDI", "prior_serious"], y="Y_fatal"), "RDI") | {"events": int(p["Y_fatal"].sum())}
    s = p[p["hours8"] >= 50_000]
    rob["hours_ge_50k"] = or_row(logit(s, ["RDI", "prior_serious"]), "RDI") | {"n": int(len(s)), "events": int(s["Y"].sum())}
    s = p[p["minor"] > 0]
    rob["minor_gt_0"] = or_row(logit(s, ["RDI", "prior_serious"]), "RDI") | {"n": int(len(s)), "events": int(s["Y"].sum())}
    out["robustness"] = rob
    # H4 predictive (LightGBM, full B baseline)
    if do_h4:
        ps = json.loads((ROOT / "results" / "pseudo_holdouts.json").read_text())
        cfg = ps["configs"][int(np.array(ps["cv_auprc"]["B"]).mean(1).argmax())]
        B = [c for c in p.columns if c.startswith("B_")]
        y = p["Y"].to_numpy()
        pb, pr, ys, ms = [], [], [], []
        for v in (2019, 2020, 2021, 2022):
            tr, te = (p["q"] <= 4 * v - 6).to_numpy(), (p["year"] == v).to_numpy()
            pb.append(an.lgb_fit_predict(p.loc[tr, B], y[tr], p.loc[te, B], cfg))
            pr.append(an.lgb_fit_predict(p.loc[tr, B + ["RDI"]], y[tr], p.loc[te, B + ["RDI"]], cfg))
            ys.append(y[te]); ms.append(p.loc[te, "MINE_ID"].to_numpy())
        yy, mm = np.concatenate(ys), np.concatenate(ms)
        pb, pr = np.concatenate(pb), np.concatenate(pr)
        d = an.boot_delta(yy, pb, pr, mm, n=1000)
        out["H4"] = {"auprc_B": float(ap(yy, pb)), "auprc_B_RDI": float(ap(yy, pr)),
                     "delta": float(ap(yy, pr) - ap(yy, pb)), **d,
                     "auroc_B": float(auc(yy, pb)), "auroc_B_RDI": float(auc(yy, pr)),
                     "n": int(len(yy)), "events": int(yy.sum())}
    return out


def main(stage):
    if stage == "confirmation":
        tags = subprocess.check_output(["git", "-C", str(ROOT), "tag"], text=True).split()
        assert "study2-frozen" in tags, "freeze first"
    p = load()
    disc = p[~p["conf"]].reset_index(drop=True)
    mE, colsE = fit_expected(disc)
    rd = np.log((mE.predict(design(disc).reindex(columns=colsE, fill_value=0.0)) + 0.5) / (disc["minor"] + 0.5))
    mu, sd = float(rd.mean()), float(rd.std())
    cuts = np.quantile(rd, [.2, .4, .6, .8])
    mE00, cols00 = fit_expected(disc, "B_deg00_w8")
    r0 = np.log((mE00.predict(design(disc).reindex(columns=cols00, fill_value=0.0)) + 0.5) / (disc["B_deg00_w8"] + 0.5))
    target = disc if stage == "discovery" else p[p["conf"]].reset_index(drop=True)
    res = {"stage": stage, "expected_model": {"pseudo_r2_deviance": float(1 - mE.deviance / mE.null_deviance),
                                              "n_params": len(colsE)},
           "rdi_discovery_mean": mu, "rdi_discovery_sd": sd, "quintile_cuts": cuts.tolist(),
           **analyse(target, mE, colsE, mu, sd, cuts, mE00, cols00, float(r0.mean()), float(r0.std()))}
    hp = [res["H2"]["trend"]["p"], res["H3"]["p"], res["H4"]["p_one_sided"] if "H4" in res else 1.0]
    res["holm_H2_H4"] = dict(zip(["H2", "H3", "H4"], an.holm({"H2": hp[0], "H3": hp[1], "H4": hp[2]}).values())) \
        if False else an.holm({"H2": hp[0], "H3": hp[1], "H4": hp[2]})
    (ROOT / "results" / f"study2_{stage}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
