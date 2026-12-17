"""Study 4 (prereg/STUDY4_PLAN.md, tag study4-plan): documented concealment (30 CFR 50.20 citations)
and reconciliation with earlier pyramid studies.

  python code/23_study4.py discovery
  python code/23_study4.py confirmation    (requires tag study4-frozen)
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

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402


def _mod(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


s2 = _mod("s2", "20_study2.py")
s3 = _mod("s3", "21_study3.py")
bp = _mod("bp", "02_build_panel.py")
EXPO = ["lh", "le", "lh2", "le2"]


def part50_counts():
    cols = ["VIOLATION_NO", "MINE_ID", "PART_SECTION", "VIOLATION_ISSUE_DT"]
    v = pd.concat([loader.read_parquet("data/raw/violations.parquet", note="23_study4", columns=cols),
                   loader.read_parquet("data/holdout_locked/violations_holdout.parquet", note="23_study4", columns=cols)])
    v["VIOLATION_NO"] = v["VIOLATION_NO"].astype("string").str.strip().str.strip('"')
    v = v.drop_duplicates("VIOLATION_NO")
    v["MINE_ID"] = bp.clean_id(v["MINE_ID"])
    v["q"] = bp.q_of_date(bp.to_date(v["VIOLATION_ISSUE_DT"]))
    v = v[v["MINE_ID"].notna() & v["q"].notna()].copy()
    v["q"] = v["q"].astype("int64")
    ps = v["PART_SECTION"].astype("string").str.strip().str.strip('"').fillna("")
    v["p5020"] = ps.str.startswith("50.20").astype(int)
    v["p50any"] = ps.str.match(r"^50\.(10|11|12|20)").astype(int)
    return v.groupby(["MINE_ID", "q"])[["p5020", "p50any"]].sum().reset_index()


def add_window(p, c):
    p = p.copy()
    p["MINE_ID"] = p["MINE_ID"].astype("string")
    c["MINE_ID"] = c["MINE_ID"].astype("string")
    acc = np.zeros((len(p), 2))
    for k in range(8):
        m = p[["MINE_ID", "q"]].assign(q=p["q"] - k).merge(c, on=["MINE_ID", "q"], how="left")
        acc += m[["p5020", "p50any"]].fillna(0).to_numpy()
    p["P50"] = (acc[:, 0] > 0).astype(float)
    p["P50_any"] = (acc[:, 1] > 0).astype(float)
    return p


def logit_noexpo(p, extra, y="Y"):
    X = s2.design(p, extra=extra).drop(columns=EXPO)
    # convergence handling (discovery log, item 1): the coal/metal dummy is collinear with canvass
    X = X.drop(columns=[c for c in X.columns if c.startswith("B_cat_COAL_METAL_IND")])
    keep = X.columns[(X != 0).any() | (X.columns == "const")]
    X = X[keep]
    yv = p[y].to_numpy(float)
    dummy = [c for c in X.columns if c.startswith(tuple(s2.CATS) + ("yr_",))]
    X = X.drop(columns=[c for c in dummy if yv[X[c].to_numpy() == 1].sum() == 0])
    return sm.GLM(yv, X, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": pd.factorize(p["MINE_ID"])[0]}, maxiter=100)


def analyse(d):
    enf = ["log_" + c for c in s2.ENF]
    out = {"n": int(len(d)), "mines": int(d["MINE_ID"].nunique()), "events": int(d["Y"].sum()),
           "share_P50": float(d["P50"].mean()), "events_P50": int(d.loc[d["P50"] == 1, "Y"].sum())}
    m9 = s2.logit(d, ["P50", "prior_serious", *enf])
    out["H9"] = s2.or_row(m9, "P50")
    d = d.assign(XxP=d["X_TOT"] * d["P50"])
    m10 = s2.logit(d, ["X_TOT", "P50", "XxP", "prior_serious", *enf])
    out["H10"] = s2.or_row(m10, "XxP") | {"X_TOT_main": s2.or_row(m10, "X_TOT")}
    m11a = logit_noexpo(d, ["NI_raw", "prior_serious"])
    m11b = s2.logit(d, ["NI_raw", "prior_serious"])
    m11c = s2.logit(d, ["MI_raw", "prior_serious"])
    m11c0 = logit_noexpo(d, ["MI_raw", "prior_serious"])
    a, b = s2.or_row(m11a, "NI_raw"), s2.or_row(m11b, "NI_raw")
    out["H11a_NI_no_exposure"] = a
    out["H11b_NI_with_exposure"] = b | {"met": bool(abs(np.log(b["or"])) < abs(np.log(a["or"])) and b["ci95"][0] <= 1 <= b["ci95"][1])}
    out["H11c_MI_with_exposure"] = s2.or_row(m11c, "MI_raw")
    out["MI_no_exposure_descriptive"] = s2.or_row(m11c0, "MI_raw")
    one = lambda r: r["p"] / 2 if r["or"] > 1 else 1 - r["p"] / 2  # noqa: E731
    out["holm"] = s2.an.holm({"H9": out["H9"]["p"], "H10": out["H10"]["p"],
                              "H11a": one(a), "H11c": one(out["H11c_MI_with_exposure"])})
    # exploratory
    ex = {}
    for lab, s in (("P50=1", d[d["P50"] == 1]), ("P50=0", d[d["P50"] == 0])):
        try:
            ex[f"X_TOT_within_{lab}"] = s2.or_row(s2.logit(s.reset_index(drop=True), ["X_TOT", "prior_serious", *enf]), "X_TOT") | {"events": int(s["Y"].sum())}
        except Exception as e:  # noqa: BLE001
            ex[f"X_TOT_within_{lab}"] = {"error": str(e)[:200]}
    ex["H9_P50_any"] = s2.or_row(s2.logit(d, ["P50_any", "prior_serious", *enf]), "P50_any")
    terc = pd.qcut(d["hours8"].rank(method="first"), 3, labels=["small", "medium", "large"])
    ex["share_P50_by_size"] = {k: float(d.loc[(terc == k).to_numpy(), "P50"].mean()) for k in ("small", "medium", "large")}
    out["exploratory"] = ex
    return out


def main(stage):
    if stage == "confirmation":
        assert "study4-frozen" in subprocess.check_output(["git", "-C", str(ROOT), "tag"], text=True).split()
    p = s3.load_all()
    p = add_window(p, part50_counts())
    disc = p[(~p["conf"]) & (p["period"] == "train")].reset_index(drop=True)
    models = {}
    for k, col in (("X_TOT", "minor"),):
        m, cols = s2.fit_expected(disc, col)
        e = m.predict(s2.design(disc).reindex(columns=cols, fill_value=0.0))
        r = np.log((disc[col] + 0.5) / (e + 0.5))
        models[k] = (col, (m, cols, float(r.mean()), float(r.std())))
    P = s3.build(p, models)
    for k, col in (("NI_raw", "B_deg00_w8"), ("MI_raw", "minor")):
        raw = np.log1p(P[col])
        dr = np.log1p(disc[col])
        P[k] = (raw - dr.mean()) / dr.std()
    if stage == "discovery":
        sets = {"discovery_train": P[(~P["conf"]) & (P["period"] == "train")]}
    else:
        sets = {"confirmation_mines_train": P[P["conf"] & (P["period"] == "train")],
                "all_mines_2024_holdout_period": P[P["period"] == "holdout"]}
    res = {"stage": stage}
    for name, d in sets.items():
        res[name] = analyse(d.reset_index(drop=True))
    (ROOT / "results" / f"study4_{stage}.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main(sys.argv[1])
