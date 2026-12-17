"""Study 3 (prereg/STUDY3_PLAN.md, tag study3-plan).

  python code/21_study3.py discovery
  python code/21_study3.py confirmation    (requires tag study3-frozen; confirmation mines + 2024 holdout period)
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import norm

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402

spec = importlib.util.spec_from_file_location("s2", ROOT / "code" / "20_study2.py")
s2 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s2)
S_MIN = 3


def load_all():
    p = loader.read_parquet("data/processed/panel.parquet", note="21_study3")
    p = p[p["period"].isin(["train", "holdout"])].copy()
    p["hours8"] = np.expm1(p["B_log_hours_w8"])
    p = p[p["hours8"] >= s2.MIN_HOURS].reset_index(drop=True)
    p["lh"] = np.log(p["hours8"]); p["le"] = np.log1p(p["B_employees_w8"])
    p["lh2"], p["le2"] = p["lh"] ** 2, p["le"] ** 2
    p["minor"] = p["B_deg0304_w8"] + p["B_deg0506_w8"]
    p["prior_serious"] = (p["B_serious_w8"] > 0).astype(float)
    for c in s2.ENF:
        p["log_" + c] = np.log1p(p[c].clip(lower=0))
    p["conf"] = s2.is_conf(p["MINE_ID"])
    return p


def expected(m, cols, p):
    q = p.copy()
    q.loc[q["period"] == "holdout", "year"] = 2022
    return m.predict(s2.design(q).reindex(columns=cols, fill_value=0.0))


def build(p, models):
    p = p.copy()
    for k, (col, (m, cols, mu, sd)) in models.items():
        e = expected(m, cols, p)
        p[k] = (np.log((p[col] + 0.5) / (e + 0.5)) - mu) / sd
    tot = p["B_deg0304_w8"] + p["B_deg0506_w8"]
    p["S_raw"] = np.where(tot >= S_MIN, p["B_deg0304_w8"] / tot.clip(lower=1), np.nan)
    return p


def wald_diff(m, a, b):
    cov = m.cov_params()
    d = m.params[a] - m.params[b]
    se = np.sqrt(cov.loc[a, a] + cov.loc[b, b] - 2 * cov.loc[a, b])
    return {"diff_log_or": float(d), "se": float(se), "p_one_sided": float(1 - norm.cdf(d / se))}


def twoway_demean(df, cols, g1, g2, iters=30):
    X = df[cols].to_numpy(float).copy()
    a, b = pd.factorize(df[g1])[0], pd.factorize(df[g2])[0]
    for _ in range(iters):
        for g in (a, b):
            sums = np.zeros((g.max() + 1, X.shape[1])); np.add.at(sums, g, X)
            cnt = np.bincount(g)[:, None]
            X -= (sums / cnt)[g]
    return X


def analyse(p, S_mu, S_sd):
    out = {"n": int(len(p)), "mines": int(p["MINE_ID"].nunique()), "events": int(p["Y"].sum()),
           "base_rate": float(p["Y"].mean())}
    m5 = s2.logit(p, ["X_DA", "X_LS", "X_NI", "prior_serious"])
    out["H5"] = {k: s2.or_row(m5, k) for k in ("X_DA", "X_LS", "X_NI")}
    out["H5"]["H5b_DA_minus_LS"] = wald_diff(m5, "X_DA", "X_LS")
    q = p[p["S_raw"].notna()].copy()
    q["S"] = (q["S_raw"] - S_mu) / S_sd
    m6 = s2.logit(q, ["S", "X_TOT", "prior_serious"])
    out["H6"] = s2.or_row(m6, "S") | {"n": int(len(q)), "events": int(q["Y"].sum())}
    # H7: two-way FE linear probability model
    cols = ["Y", "X_TOT", "lh", "le", "lh2", "le2", "prior_serious"]
    Z = twoway_demean(p, cols, "MINE_ID", "q")
    ols = sm.OLS(Z[:, 0], Z[:, 1:]).fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(p["MINE_ID"])[0]})
    b, se = ols.params[0], ols.bse[0]
    out["H7"] = {"coef_per_sd": float(b), "ci95": [float(b - 1.96 * se), float(b + 1.96 * se)],
                 "p_two_sided": float(ols.pvalues[0]), "relative_to_base_rate": float(b / p["Y"].mean())}
    # H8 quantity: Study 2 H1 model (deficit = -X_TOT)
    m8 = s2.logit(p.assign(RDI=-p["X_TOT"]), ["RDI", "prior_serious"])
    out["H8_rdi"] = s2.or_row(m8, "RDI")
    return out


def exploratory(p):
    res = {}
    t = p[(p["year"] >= 2019) & (p["year"] <= 2022)].copy()
    t["ss_rate"] = t["B_ss_w8"] / t["B_insp_hours_w8"].replace(0, np.nan)
    f_enf = t["ss_rate"] >= t["ss_rate"].quantile(0.95)
    f_rep = t["X_TOT"] >= t["X_TOT"].quantile(0.95)
    cells = {}
    for a in (True, False):
        for b in (True, False):
            s = (f_enf == a) & (f_rep == b)
            cells[f"enforcement_flag={a}|reporting_flag={b}"] = {"n": int(s.sum()), "events": int(t.loc[s, "Y"].sum()),
                                                                 "rate": float(t.loc[s, "Y"].mean()) if s.any() else None}
    res["targeting_2019_2022"] = {"cells": cells, "base_rate": float(t["Y"].mean()),
                                  "overlap_share_of_reporting_flag": float((f_enf & f_rep).sum() / f_rep.sum())}
    terc = pd.qcut(p["hours8"].rank(method="first"), 3, labels=["small", "medium", "large"])
    res["by_size"] = {}
    for lab in ("small", "medium", "large"):
        s = p[(terc == lab).to_numpy()]
        res["by_size"][lab] = s2.or_row(s2.logit(s, ["X_TOT", "prior_serious"]), "X_TOT") | {"events": int(s["Y"].sum())}
    return res


def main(stage):
    if stage == "confirmation":
        assert "study3-frozen" in subprocess.check_output(["git", "-C", str(ROOT), "tag"], text=True).split()
    p = load_all()
    disc = p[(~p["conf"]) & (p["period"] == "train")].reset_index(drop=True)
    models = {}
    for k, col in (("X_DA", "B_deg0304_w8"), ("X_LS", "B_deg0506_w8"), ("X_NI", "B_deg00_w8"), ("X_TOT", "minor")):
        m, cols = s2.fit_expected(disc, col)
        e = m.predict(s2.design(disc).reindex(columns=cols, fill_value=0.0))
        r = np.log((disc[col] + 0.5) / (e + 0.5))
        models[k] = (col, (m, cols, float(r.mean()), float(r.std())))
    tot = disc["B_deg0304_w8"] + disc["B_deg0506_w8"]
    sv = (disc["B_deg0304_w8"] / tot.clip(lower=1))[tot >= S_MIN]
    S_mu, S_sd = float(sv.mean()), float(sv.std())
    P = build(p, models)
    if stage == "discovery":
        sets = {"discovery_train": P[(~P["conf"]) & (P["period"] == "train")]}
    else:
        sets = {"confirmation_mines_train": P[P["conf"] & (P["period"] == "train")],
                "all_mines_2024_holdout_period": P[P["period"] == "holdout"]}
    res = {"stage": stage}
    for name, d in sets.items():
        d = d.reset_index(drop=True)
        r = analyse(d, S_mu, S_sd)
        ps = {"H5a": r["H5"]["X_DA"]["p"] / 2 if r["H5"]["X_DA"]["or"] > 1 else 1 - r["H5"]["X_DA"]["p"] / 2,
              "H5b": r["H5"]["H5b_DA_minus_LS"]["p_one_sided"], "H6": r["H6"]["p"],
              "H7": r["H7"]["p_two_sided"] / 2 if r["H7"]["coef_per_sd"] > 0 else 1 - r["H7"]["p_two_sided"] / 2}
        r["holm"] = s2.an.holm(ps)
        if name != "all_mines_2024_holdout_period":
            r["exploratory"] = exploratory(d)
        res[name] = r
    (ROOT / "results" / f"study3_{stage}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
