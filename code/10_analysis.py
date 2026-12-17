"""Final analysis (time-budgeted design; prereg Section 5, docs/REDESIGN.md, deviation 6).

  python code/10_analysis.py pseudo    training data only: pseudo-holdout years 2019-2022 (A1)
  python code/10_analysis.py holdout   ONE run on the locked holdout: H1-H5, A2 specification curve,
                                       A3/A4 negative controls, A7 comparator, A8 decision value

Blocks: B baseline; T = rule-based R1-R10 + embedding E1-E3 (levels and drifts); C = Rosen et al. climate.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402
import progress  # noqa: E402

SEED = 20261208
N_CONFIG = 12
N_BOOT = 1000
N_SHUFFLE = 20
FOLD_YEARS = list(range(2016, 2023))
PSEUDO_YEARS = [2019, 2020, 2021, 2022]
RES = ROOT / "results"


# ------------------------------------------------------------------ data
def load(with_holdout: bool):
    d = "data/processed/"
    panel = loader.read_parquet(d + "panel.parquet", note="10_analysis")
    R = loader.read_parquet(d + "text_R.parquet", note="10_analysis")
    E = loader.read_parquet(d + "text_E_minilm.parquet", note="10_analysis")
    C = loader.read_parquet(d + "text_C.parquet", note="10_analysis")
    df = (panel.merge(R, on=["MINE_ID", "q"], how="left").merge(E, on=["MINE_ID", "q"], how="left")
          .merge(C, on=["MINE_ID", "q"], how="left"))
    if not with_holdout:
        df = df[df["period"] == "train"]
    return df.reset_index(drop=True)


def blocks(df):
    B = [c for c in df.columns if c.startswith("B_")]
    R_lvl = [c for c in df.columns if c.startswith("R") and c.endswith("_level") and not c.startswith(("R2a", "R2b", "R2c"))]
    R_dr = [c.replace("_level", "_drift") for c in R_lvl]
    E_lvl = ["E2_disp_level", "E3_peer_level"]
    E_dr = ["E1_excess_drift", "E2_disp_drift", "E3_peer_drift"]
    C = ["C_climate_level", "C_climate_drift"]
    flags = ["drift_missing", "drift_missing_E"]
    return {"B": B, "R_lvl": R_lvl, "R_dr": R_dr, "E_lvl": E_lvl, "E_dr": E_dr, "C": C, "flags": flags}


def model_sets(K):
    T = K["R_lvl"] + K["R_dr"] + K["E_lvl"] + K["E_dr"] + K["flags"]
    return {
        "B": K["B"],
        "B+T": K["B"] + T,
        "B+C": K["B"] + K["C"],
        "B+C+T": K["B"] + K["C"] + T,
        "B+T_level": K["B"] + K["R_lvl"] + K["E_lvl"],
        "B+T-R": K["B"] + K["E_lvl"] + K["E_dr"] + K["flags"],
        "B+T-E": K["B"] + K["R_lvl"] + K["R_dr"] + K["flags"],
    }


# ------------------------------------------------------------------ learners
def search_space(n, seed=SEED):
    r = np.random.default_rng(seed)
    return [dict(learning_rate=float(10 ** r.uniform(-2.0, -1)), num_leaves=int(r.integers(8, 96)),
                 min_child_samples=int(r.integers(50, 400)), feature_fraction=float(r.uniform(0.4, 1.0)),
                 bagging_fraction=float(r.uniform(0.6, 1.0)), bagging_freq=1,
                 lambda_l2=float(10 ** r.uniform(-2, 2)), max_depth=int(r.choice([-1, 4, 6])),
                 n_estimators=int(r.integers(150, 500)))
            for _ in range(n)]


def lgb_fit_predict(Xtr, ytr, Xte, params, seed=SEED):
    p = dict(objective="binary", verbose=-1, seed=seed, deterministic=True, n_jobs=12, **params)
    n = p.pop("n_estimators")
    m = lgb.train(p, lgb.Dataset(Xtr, ytr), num_boost_round=n)
    return m.predict(Xte)


def logit_fit_predict(Xtr, ytr, Xte):
    cats = [c for c in Xtr.columns if str(Xtr[c].dtype) == "category"]
    nums = [c for c in Xtr.columns if c not in cats]
    pre = ColumnTransformer([("n", StandardScaler(), nums),
                             ("c", OneHotEncoder(handle_unknown="ignore", min_frequency=50), cats)])
    m = make_pipeline(pre, LogisticRegression(C=0.1, max_iter=2000))
    Xtr, Xte = Xtr.copy(), Xte.copy()
    Xtr[nums], Xte[nums] = Xtr[nums].fillna(0), Xte[nums].fillna(0)
    for c in cats:
        Xtr[c], Xte[c] = Xtr[c].astype(str), Xte[c].astype(str)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def train_mask(df, v):
    return df["q"].to_numpy() <= 4 * v - 6


def cv_matrix(df, cols, configs, years, y="Y"):
    out = np.zeros((len(configs), len(years)))
    yy = df[y].to_numpy()
    for j, v in enumerate(years):
        tr, va = train_mask(df, v), (df["year"] == v).to_numpy()
        for i, c in enumerate(configs):
            out[i, j] = average_precision_score(yy[va], lgb_fit_predict(df.loc[tr, cols], yy[tr], df.loc[va, cols], c))
    return out


# ------------------------------------------------------------------ inference
def boot_delta(y, p0, p1, mines, n=N_BOOT, seed=SEED):
    r = np.random.default_rng(seed)
    um, inv = np.unique(mines, return_inverse=True)
    groups = [np.flatnonzero(inv == k) for k in range(len(um))]
    d = []
    for _ in range(n):
        idx = np.concatenate([groups[k] for k in r.integers(0, len(um), len(um))])
        if y[idx].sum() == 0:
            continue
        d.append(average_precision_score(y[idx], p1[idx]) - average_precision_score(y[idx], p0[idx]))
    d = np.array(d)
    return {"ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
            "p_one_sided": float((d <= 0).mean())}


def metrics(y, p):
    k1, k5 = max(1, int(round(0.01 * len(y)))), max(1, int(round(0.05 * len(y))))
    o = np.argsort(-p)
    return {"auprc": float(average_precision_score(y, p)), "auroc": float(roc_auc_score(y, p)),
            "brier": float(brier_score_loss(y, p)),
            "precision_top1": float(y[o[:k1]].mean()), "recall_top1": float(y[o[:k1]].sum() / y.sum()),
            "precision_top5": float(y[o[:k5]].mean()), "recall_top5": float(y[o[:k5]].sum() / y.sum())}


def compare(y, preds, a, b, mines):
    da, db = average_precision_score(y, preds[a]), average_precision_score(y, preds[b])
    r = {"base": a, "model": b, "auprc_base": float(da), "auprc_model": float(db), "delta": float(db - da),
         "rel_lift": float((db - da) / da)}
    r.update(boot_delta(y, preds[a], preds[b], mines))
    return r


def holm(ps: dict):
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m, out, run = len(items), {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


# ------------------------------------------------------------------ stages
def pseudo():
    t0 = time.time()
    df = load(False)
    df = df[df["eligible_primary"] == 1].reset_index(drop=True)
    S = model_sets(blocks(df))
    sets = {k: S[k] for k in ("B", "B+T", "B+C", "B+C+T")}
    configs = search_space(N_CONFIG)
    years = [u for u in FOLD_YEARS if u < max(PSEUDO_YEARS)]
    cv = {}
    for i, (k, cols) in enumerate(sets.items()):
        cv[k] = cv_matrix(df, cols, configs, years)
        progress.update("Practice-year models (2019-2022)", i + 1, len(sets) + 1, "running", started=t0)
    y = df["Y"].to_numpy()
    out = []
    for v in PSEUDO_YEARS:
        use = [j for j, u in enumerate(years) if u < v]
        best = {k: configs[int(cv[k][:, use].mean(1).argmax())] for k in sets}
        tr, te = train_mask(df, v), (df["year"] == v).to_numpy()
        pr = {k: lgb_fit_predict(df.loc[tr, c], y[tr], df.loc[te, c], best[k]) for k, c in sets.items()}
        mines = df.loc[te, "MINE_ID"].to_numpy()
        row = {"year": v, "n": int(te.sum()), "events": int(y[te].sum()), "base_rate": float(y[te].mean()),
               "metrics": {k: metrics(y[te], p) for k, p in pr.items()},
               "B+T_vs_B": compare(y[te], pr, "B", "B+T", mines),
               "B+C_vs_B": compare(y[te], pr, "B", "B+C", mines),
               "B+C+T_vs_B+C": compare(y[te], pr, "B+C", "B+C+T", mines)}
        print(json.dumps({k: row[k] for k in ("year", "n", "events")}),
              {k: round(row[k]["delta"], 4) for k in ("B+T_vs_B", "B+C_vs_B", "B+C+T_vs_B+C")}, flush=True)
        out.append(row)
    sel = {k: configs[int(cv[k].mean(1).argmax())] for k in sets}  # all fold years 2016-2021 for later
    (RES / "pseudo_holdouts.json").write_text(json.dumps({"n_config": N_CONFIG, "rows": len(df),
                                                          "years": out, "cv_auprc": {k: v.tolist() for k, v in cv.items()},
                                                          "configs": configs}, indent=1))
    progress.update("Practice-year models (2019-2022)", len(sets) + 1, len(sets) + 1, "done")


def shuffle_T(df, Tcols, keys, rng):
    """Replace each row's T features with those of a random row in the same key group (vectorized)."""
    g = df.groupby(keys, observed=True, sort=False).ngroup().to_numpy()
    n = len(g)
    src = np.empty(n, dtype=np.int64)
    src[np.lexsort((np.arange(n), g))] = np.lexsort((rng.random(n), g))
    out = df.copy()
    out[Tcols] = df[Tcols].to_numpy()[src]
    return out


def holdout():
    t0 = time.time()
    steps, step = 10, 0
    def tick(note):
        nonlocal step
        step += 1
        progress.update("Locked holdout run (2024-2025)", step, steps, "running", note, started=t0)
        print(f"[{time.time() - t0:.0f}s] {note}", flush=True)
    full = load(True)
    K = blocks(full)
    S = model_sets(K)
    T = [c for c in S["B+T"] if c not in K["B"]]
    configs = search_space(N_CONFIG)
    df = full[full["eligible_primary"] == 1].reset_index(drop=True)
    tr = (df["period"] == "train").to_numpy()
    te = (df["period"] == "holdout").to_numpy()
    y = df["Y"].to_numpy()
    mines = df.loc[te, "MINE_ID"].to_numpy()
    trd = df[tr].reset_index(drop=True)
    # Configurations chosen on training folds 2016-2021 in the pseudo stage (frozen before unlock);
    # ablation and level-only models reuse the B+T configuration (time budget, deviation 6).
    ps = json.loads((RES / "pseudo_holdouts.json").read_text())
    cv = {k: np.array(v) for k, v in ps["cv_auprc"].items()}
    best = {k: ps["configs"][int(cv[k].mean(1).argmax())] for k in cv}
    for k in ("B+T_level", "B+T-R", "B+T-E"):
        best[k] = best["B+T"]
    tick("hyper-parameters taken from training-fold selection (frozen)")
    pr = {k: lgb_fit_predict(df.loc[tr, c], y[tr], df.loc[te, c], best[k]) for k, c in S.items()}
    tick("models fitted on all training origins; holdout scored")
    yt = y[te]
    res = {"n_holdout": int(te.sum()), "events": int(yt.sum()), "base_rate": float(yt.mean()),
           "share_of_all_holdout_events_in_primary": float(yt.sum() / full.loc[full["period"] == "holdout", "Y"].sum()),
           "metrics": {k: metrics(yt, p) for k, p in pr.items()}, "configs": best}
    res["H1"] = compare(yt, pr, "B", "B+T", mines)
    res["H1"]["supported"] = res["H1"]["p_one_sided"] < 0.05
    res["H1"]["practically_meaningful"] = res["H1"]["supported"] and res["H1"]["rel_lift"] >= 0.10
    res["H2"] = compare(yt, pr, "B+T_level", "B+T", mines)
    h3r, h3e = compare(yt, pr, "B+T-R", "B+T", mines), compare(yt, pr, "B+T-E", "B+T", mines)
    res["H3"] = {"remove_R": h3r, "remove_E": h3e, "p_one_sided": min(1.0, 2 * min(h3r["p_one_sided"], h3e["p_one_sided"]))}
    res["H5"] = compare(yt, pr, "B+C", "B+C+T", mines)
    res["C_vs_B"] = compare(yt, pr, "B", "B+C", mines)
    tick("H1, H2, H3, H5 and comparator tested")

    # H4 / A3: donor text from another mine, same state x coal/metal x quarter (train and holdout)
    rng = np.random.default_rng(SEED)
    keys = ["B_cat_STATE", "B_cat_COAL_METAL_IND", "q"]
    null = []
    for r in range(N_SHUFFLE):
        sh = shuffle_T(df, T, keys, rng)
        p = lgb_fit_predict(sh.loc[tr, S["B+T"]], y[tr], sh.loc[te, S["B+T"]], best["B+T"], seed=SEED + r)
        null.append(average_precision_score(yt, p) - res["H1"]["auprc_base"])
    res["H4"] = {"real_delta": res["H1"]["delta"], "shuffled_delta_mean": float(np.mean(null)),
                 "shuffled_delta_p95": float(np.quantile(null, .95)), "n_shuffles": N_SHUFFLE,
                 "p_one_sided": float((np.sum(np.array(null) >= res["H1"]["delta"]) + 1) / (N_SHUFFLE + 1))}
    tick("H4 donor-text negative control")
    # A4: within-mine time permutation
    null = []
    for r in range(N_SHUFFLE):
        sh = shuffle_T(df, T, ["MINE_ID"], rng)
        p = lgb_fit_predict(sh.loc[tr, S["B+T"]], y[tr], sh.loc[te, S["B+T"]], best["B+T"], seed=SEED + r)
        null.append(average_precision_score(yt, p) - res["H1"]["auprc_base"])
    res["A4_time_permutation"] = {"shuffled_delta_mean": float(np.mean(null)),
                                  "shuffled_delta_p95": float(np.quantile(null, .95)),
                                  "p_one_sided": float((np.sum(np.array(null) >= res["H1"]["delta"]) + 1) / (N_SHUFFLE + 1))}
    tick("A4 within-mine time-permutation control")
    res["holm_H2_H5"] = holm({"H2": res["H2"]["p_one_sided"], "H3": res["H3"]["p_one_sided"],
                              "H4": res["H4"]["p_one_sided"], "H5": res["H5"]["p_one_sided"]})

    # A2: specification curve (learner x outcome x population x feature form)
    spec = []
    pops = {"primary(>=3 reports)": full["eligible_primary"] == 1, ">=1 report": full["n_narr_w8"] >= 1}
    outs = [o for o in ("Y", "Y_fatal", "Y_cluster", "Y_immed") if o in full.columns]
    forms = {"level+drift": S["B+T"], "level only": S["B+T_level"]}
    for pn, pm in pops.items():
        d = full[pm.to_numpy()].reset_index(drop=True)
        dtr, dte = (d["period"] == "train").to_numpy(), (d["period"] == "holdout").to_numpy()
        for o in outs:
            yy = d[o].to_numpy()
            if yy[dte].sum() < 5:
                continue
            for learner in ("lightgbm", "logit"):
                fit = ((lambda a, b, c: lgb_fit_predict(a, b, c, best["B"])) if learner == "lightgbm"
                       else logit_fit_predict)
                pb = fit(d.loc[dtr, S["B"]], yy[dtr], d.loc[dte, S["B"]])
                for fn, cols in forms.items():
                    fit2 = ((lambda a, b, c: lgb_fit_predict(a, b, c, best["B+T"])) if learner == "lightgbm"
                            else logit_fit_predict)
                    pt = fit2(d.loc[dtr, cols], yy[dtr], d.loc[dte, cols])
                    ab, at = average_precision_score(yy[dte], pb), average_precision_score(yy[dte], pt)
                    spec.append({"population": pn, "outcome": o, "learner": learner, "form": fn,
                                 "events": int(yy[dte].sum()), "auprc_B": float(ab), "auprc_BT": float(at),
                                 "delta": float(at - ab), "rel_lift": float((at - ab) / ab)})
    res["spec_curve"] = spec
    res["spec_curve_share_positive"] = float(np.mean([s["delta"] > 0 for s in spec]))
    tick("A2 specification curve")
    (RES / "holdout_results.json").write_text(json.dumps(res, indent=1))
    progress.update("Locked holdout run (2024-2025)", steps, steps, "done")
    print(json.dumps({k: res[k] for k in ("n_holdout", "events", "base_rate", "H1")}, indent=1))


if __name__ == "__main__":
    {"pseudo": pseudo, "holdout": holdout}[sys.argv[1]]()
