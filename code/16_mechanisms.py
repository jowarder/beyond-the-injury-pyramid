"""Exploratory follow-ups to Reviewer 2 (round 1). Training years unless stated.

1. Seed variance of ΔAUPRC (B vs B+T), practice years 2019-2022, 10 LightGBM seeds.
2. Fingerprint mechanism: within-mine stability (ICC) of text features vs baseline features, and in-sample vs
   out-of-sample AUPRC for B, B+T and B+donor text.
3. What is the text a proxy for: text-only risk score (out of sample) and its rank correlation with baseline
   quantities; share of text-only AUPRC above base rate retained after adding single B families.
4. Holdout calibration and decision curve: reproduces the confirmatory B and B+T predictions (deterministic;
   checks AUPRC equals the confirmatory values) and reports calibration and net benefit. Descriptive only.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
spec = importlib.util.spec_from_file_location("an", ROOT / "code" / "10_analysis.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
spec2 = importlib.util.spec_from_file_location("au", ROOT / "code" / "15_design_audit.py")
au = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(au)

SEED = 20261208
YEARS = [2019, 2020, 2021, 2022]


def icc1(values, groups):
    """One-way random-effects ICC(1) for unbalanced groups."""
    d = pd.DataFrame({"v": values, "g": groups}).dropna()
    g = d.groupby("g")["v"]
    n_i = g.size()
    d = d[d["g"].isin(n_i[n_i >= 2].index)]
    g = d.groupby("g")["v"]
    k = len(n_i[n_i >= 2])
    N = len(d)
    grand = d["v"].mean()
    msb = (g.size() * (g.mean() - grand) ** 2).sum() / (k - 1)
    msw = ((d["v"] - g.transform("mean")) ** 2).sum() / (N - k)
    n0 = (N - (g.size() ** 2).sum() / N) / (k - 1)
    return float((msb - msw) / (msb + (n0 - 1) * msw))


def main():
    out = {}
    df = an.load(True)
    df = df[df["eligible_primary"] == 1].reset_index(drop=True)
    K = an.blocks(df)
    S = an.model_sets(K)
    B, T = K["B"], [c for c in S["B+T"] if c not in K["B"]]
    ps = json.loads((ROOT / "results" / "pseudo_holdouts.json").read_text())
    cv = {k: np.array(v) for k, v in ps["cv_auprc"].items()}
    cfgB = ps["configs"][int(cv["B"].mean(1).argmax())]
    cfgT = ps["configs"][int(cv["B+T"].mean(1).argmax())]
    is_train = (df["period"] == "train").to_numpy()
    y = df["Y"].to_numpy()
    tr_ = df[is_train]

    # 2a. ICC of features within mine (training origins)
    num = lambda c: str(df[c].dtype) != "category"  # noqa: E731
    out["icc_within_mine"] = {
        "text_T_level": {c: icc1(tr_[c].to_numpy(float), tr_["MINE_ID"].to_numpy()) for c in T if c.endswith("_level")},
        "baseline_examples": {c: icc1(tr_[c].to_numpy(float), tr_["MINE_ID"].to_numpy())
                              for c in ["B_log_hours_w8", "B_n_narr_w8", "B_violations_w8", "B_ss_rate_w8",
                                        "B_inj_rate_200k_w8", "B_serious_w8"] if num(c)}}
    out["icc_within_mine"]["text_T_level_median"] = float(np.median(list(out["icc_within_mine"]["text_T_level"].values())))
    out["icc_within_mine"]["baseline_median"] = float(np.median(list(out["icc_within_mine"]["baseline_examples"].values())))
    print(json.dumps(out["icc_within_mine"], indent=1), flush=True)

    # donor text (same keys as H4)
    rng = np.random.default_rng(SEED)
    don = an.shuffle_T(df, T, ["B_cat_STATE", "B_cat_COAL_METAL_IND", "q"], rng)

    # 1 + 2b + 3, per practice year
    seeds = list(range(10))
    sv = {"B": {s: [] for s in seeds}, "B+T": {s: [] for s in seeds}}
    ins = {"B": [], "B+T": [], "B+donor": []}
    oos = {"B": [], "B+T": [], "B+donor": [], "T_only": []}
    ys, ins_y, frames = [], [], []
    for v in YEARS:
        tr = is_train & (df["q"].to_numpy() <= 4 * v - 6)
        te = is_train & (df["year"] == v).to_numpy()
        ys.append(y[te])
        for s in seeds:
            sv["B"][s].append(an.lgb_fit_predict(df.loc[tr, B], y[tr], df.loc[te, B], cfgB, seed=SEED + 100 + s))
            sv["B+T"][s].append(an.lgb_fit_predict(df.loc[tr, B + T], y[tr], df.loc[te, B + T], cfgT, seed=SEED + 100 + s))
        # in-sample vs out-of-sample (same config cfgT for all three, so only the features differ)
        sub = np.flatnonzero(tr)
        sub = np.random.default_rng(SEED + v).choice(sub, size=min(30000, len(sub)), replace=False)
        ins_y.append(y[sub])
        for name, X in (("B", df[B]), ("B+T", df[B + T]), ("B+donor", pd.concat([df[B], don[T]], axis=1))):
            Xtr, Xte = X.loc[tr], X.loc[te]
            p_in = an.lgb_fit_predict(Xtr, y[tr], X.iloc[sub], cfgT)
            ins[name].append(p_in)
            oos[name].append(an.lgb_fit_predict(Xtr, y[tr], Xte, cfgT))
        oos["T_only"].append(an.lgb_fit_predict(df.loc[tr, T], y[tr], df.loc[te, T], cfgT))
        frames.append(df.loc[te, ["MINE_ID", "B_log_hours_w8", "B_n_narr_w8", "B_violations_w8", "B_ss_w8",
                                  "B_inspections_w8", "B_deg0304_w8", "B_serious_w8", "B_narr_mean_chars_w8"]])
        print("year", v, "done", flush=True)
    yy, iy = np.concatenate(ys), np.concatenate(ins_y)
    d = [ap(yy, np.concatenate(sv["B+T"][s])) - ap(yy, np.concatenate(sv["B"][s])) for s in seeds]
    out["seed_variance"] = {"delta_auprc_by_seed": d, "mean": float(np.mean(d)), "sd": float(np.std(d, ddof=1)),
                            "min": float(min(d)), "max": float(max(d)),
                            "auprc_B_by_seed": [ap(yy, np.concatenate(sv["B"][s])) for s in seeds]}
    out["fit_gap"] = {k: {"in_sample_auprc": ap(iy, np.concatenate(ins[k])),
                          "out_of_sample_auprc": ap(yy, np.concatenate(oos[k]))} for k in ins}
    for k in out["fit_gap"]:
        g = out["fit_gap"][k]
        g["gap"] = g["in_sample_auprc"] - g["out_of_sample_auprc"]
    pt = np.concatenate(oos["T_only"])
    F = pd.concat(frames, ignore_index=True)
    out["text_only"] = {"auprc": ap(yy, pt), "auroc": float(auc(yy, pt)), "base_rate": float(yy.mean()),
                        "spearman_with": {c: float(spearmanr(pt, F[c].to_numpy(float), nan_policy="omit")[0])
                                          for c in F.columns if c != "MINE_ID"}}
    # how much of the text-only score is explained by a few baseline quantities (out of sample, logit on rank)
    Z = np.column_stack([F[c].rank(pct=True).to_numpy() for c in F.columns if c != "MINE_ID"])
    lr = LogisticRegression(max_iter=1000).fit(Z, (pt > np.median(pt)).astype(int))
    out["text_only"]["share_above_median_predicted_by_B_quantities_accuracy"] = float(lr.score(Z, (pt > np.median(pt)).astype(int)))
    print(json.dumps({k: out[k] for k in ("seed_variance", "fit_gap", "text_only")}, indent=1), flush=True)

    # 4. holdout calibration and decision curve (reproduces confirmatory predictions)
    te = (df["period"] == "holdout").to_numpy()
    pb = an.lgb_fit_predict(df.loc[is_train, B], y[is_train], df.loc[te, B], cfgB)
    pt2 = an.lgb_fit_predict(df.loc[is_train, B + T], y[is_train], df.loc[te, B + T], cfgT)
    yt = y[te]
    conf = json.loads((ROOT / "results" / "holdout_results.json").read_text())["metrics"]
    cal = {}
    for name, p in (("B", pb), ("B+T", pt2)):
        lp = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
        m = LogisticRegression(C=1e6, max_iter=1000).fit(lp[:, None], yt)
        nb = {}
        for th in (0.02, 0.05, 0.10, 0.20):
            sel = p >= th
            tp, fp = (sel & (yt == 1)).sum(), (sel & (yt == 0)).sum()
            nb[str(th)] = float(tp / len(yt) - fp / len(yt) * th / (1 - th))
        cal[name] = {"auprc_reproduced": ap(yt, p), "auprc_confirmatory": conf[name]["auprc"],
                     "mean_predicted": float(p.mean()), "observed": float(yt.mean()),
                     "calibration_slope": float(m.coef_[0, 0]), "calibration_intercept": float(m.intercept_[0]),
                     "net_benefit": nb}
    nb_all = {str(th): float(yt.mean() - (1 - yt.mean()) * th / (1 - th)) for th in (0.02, 0.05, 0.10, 0.20)}
    out["holdout_calibration_descriptive"] = {"models": cal, "net_benefit_treat_all": nb_all}
    print(json.dumps(out["holdout_calibration_descriptive"], indent=1), flush=True)
    (ROOT / "results" / "mechanisms.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
