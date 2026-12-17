"""Exploratory design audit (added after the confirmatory holdout run; see docs/AUDIT.md).

Question: how much of the apparent forecasting value of report text is produced by design choices common in
the literature, and does it survive the borrowed-text (donor) control?

Factors (practice years 2019-2022, training data only; holdout used only in `--holdout`, labeled exploratory):
  baseline: none (text vs base rate) | weak (exposure, year, mine type; as in Rosen et al. 2026) | strong (B)
  timing:   forecast (gap quarter, outcome t+2..t+4) | nogap (t+1..t+3) | concurrent (outcome t-3..t,
            the same window as the text; serious-history features removed from B)
  split:    temporal (train on origins before the test year) | random (80/20 random mine-quarter split)
  text:     T (R1-R10 + E1-E3) | C (Rosen et al. climate score)
Each cell: base, base+text, base+donor text (text of a random mine-quarter, same state x sector x quarter;
3 draws). Fixed LightGBM configuration: the B+T configuration frozen at stage2-frozen.
Also: B family ablation (what predicts serious injury) under the confirmatory design.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
spec = importlib.util.spec_from_file_location("an", ROOT / "code" / "10_analysis.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
import progress  # noqa: E402

SEED = 20261208
YEARS = [2019, 2020, 2021, 2022]
N_DONOR = 3
N_BOOT = 300
OUT = {"timing": {"forecast": "Y", "nogap": "Y_nogap", "concurrent": "Y_concurrent"}}


def families(B):
    f = {
        "exposure": [c for c in B if any(k in c for k in ("log_hours", "employees", "mine_age", "B_year", "_sub"))],
        "injury history": [c for c in B if any(k in c for k in ("deg", "inj_rate", "serious", "contractor"))],
        "enforcement": [c for c in B if any(k in c for k in ("insp", "violations", "viol_per", "_ss", "high_neg", "orders",
                                                             "s104", "o107", "penalty"))],
        "ownership change": [c for c in B if "_change" in c],
        "report volume and length": [c for c in B if "n_narr" in c or "narr_mean" in c],
        "mine type and location": [c for c in B if c.startswith("B_cat_")],
    }
    return f


def boot(y, p0, p1, mines, rng, n=N_BOOT):
    um, inv = np.unique(mines, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    starts = np.searchsorted(inv[order], np.arange(len(um)))
    ends = np.searchsorted(inv[order], np.arange(len(um)), "right")
    d = []
    for _ in range(n):
        k = rng.integers(0, len(um), len(um))
        idx = np.concatenate([order[starts[j]:ends[j]] for j in k])
        if y[idx].sum():
            d.append(ap(y[idx], p1[idx]) - ap(y[idx], p0[idx]))
    return [float(np.quantile(d, .025)), float(np.quantile(d, .975))]


def run(holdout: bool = False):
    t0 = time.time()
    df = an.load(True)
    df = df[df["eligible_primary"] == 1].reset_index(drop=True)
    K = an.blocks(df)
    S = an.model_sets(K)
    T = [c for c in S["B+T"] if c not in K["B"]]
    C = K["C"]
    B = K["B"]
    hist = [c for c in B if any(k in c for k in ("serious", "inj_rate", "q_since"))]
    weak = [c for c in B if any(k in c for k in ("log_hours", "employees", "B_year"))] + \
           ["B_cat_COAL_METAL_IND", "B_cat_CURRENT_MINE_TYPE"]
    ps = json.loads((ROOT / "results" / "pseudo_holdouts.json").read_text())
    cv = np.array(ps["cv_auprc"]["B+T"])
    cfg = ps["configs"][int(cv.mean(1).argmax())]
    rng = np.random.default_rng(SEED)
    keys = ["B_cat_STATE", "B_cat_COAL_METAL_IND", "q"]
    donors = {}
    for r in range(N_DONOR):
        sh = an.shuffle_T(df, T + C, keys, rng)
        donors[r] = sh[T + C]
    is_train = (df["period"] == "train").to_numpy()
    rnd_test = np.random.default_rng(SEED + 1).random(len(df)) < 0.2
    years = ["holdout"] if holdout else YEARS
    cells = [(b, t, s, x) for b in ("none", "weak", "strong") for t in OUT["timing"] for s in ("temporal", "random")
             for x in ("T", "C")]
    res, n_done = [], 0
    for (bl, tm, sp, tx) in cells:
        y_name = OUT["timing"][tm]
        base = {"none": [], "weak": weak, "strong": B}[bl]
        if tm == "concurrent":
            base = [c for c in base if c not in hist]
        txt = T if tx == "T" else C
        preds = {"y": [], "mine": [], "b": [], "t": [], **{f"d{r}": [] for r in range(N_DONOR)}}
        for v in years:
            if v == "holdout":
                te = (df["period"] == "holdout").to_numpy()
                tr = is_train & (df["q"].to_numpy() <= 4 * 2023 - 6) if sp == "temporal" else is_train & ~rnd_test
                if sp == "random":
                    te = te & rnd_test
            else:
                yr = (df["year"] == v).to_numpy() & is_train
                if sp == "temporal":
                    tr, te = is_train & (df["q"].to_numpy() <= 4 * v - 6), yr
                else:
                    tr, te = is_train & ~rnd_test, yr & rnd_test
            y = df[y_name].to_numpy()
            if base:
                pb = an.lgb_fit_predict(df.loc[tr, base], y[tr], df.loc[te, base], cfg)
            else:
                pb = np.full(te.sum(), y[tr].mean())
            pt = an.lgb_fit_predict(df.loc[tr, base + txt], y[tr], df.loc[te, base + txt], cfg)
            preds["y"].append(y[te]); preds["mine"].append(df.loc[te, "MINE_ID"].to_numpy())
            preds["b"].append(pb); preds["t"].append(pt)
            for r in range(N_DONOR):
                X = df[base + txt].copy()
                X[txt] = donors[r][txt].to_numpy()
                preds[f"d{r}"].append(an.lgb_fit_predict(X.loc[tr], y[tr], X.loc[te], cfg, seed=SEED + r))
        P = {k: np.concatenate(v) for k, v in preds.items()}
        yy = P["y"]
        a_b, a_t = ap(yy, P["b"]), ap(yy, P["t"])
        a_d = [ap(yy, P[f"d{r}"]) for r in range(N_DONOR)]
        roc_b = auc(yy, P["b"]) if bl != "none" else 0.5
        row = {"baseline": bl, "timing": tm, "split": sp, "text": tx, "n": int(len(yy)), "events": int(yy.sum()),
               "base_rate": float(yy.mean()), "auprc_base": a_b, "auprc_text": a_t, "delta": a_t - a_b,
               "rel_lift": (a_t - a_b) / a_b, "delta_ci95": boot(yy, P["b"], P["t"], P["mine"], rng),
               "donor_delta_mean": float(np.mean(a_d) - a_b), "donor_deltas": [float(x - a_b) for x in a_d],
               "own_minus_donor": float(a_t - np.mean(a_d)),
               "auroc_base": float(roc_b), "auroc_text": float(auc(yy, P["t"]))}
        res.append(row)
        n_done += 1
        progress.update("Design audit (exploratory)", n_done, len(cells) + 1, "running", started=t0)
        print(f"[{time.time()-t0:.0f}s] {bl:6s} {tm:10s} {sp:8s} {tx} base={a_b:.4f} text={a_t:.4f} "
              f"d={a_t-a_b:+.4f} donor={np.mean(a_d)-a_b:+.4f} rocB={roc_b:.3f} rocT={row['auroc_text']:.3f}", flush=True)

    # B family ablation under the confirmatory design (forecast, temporal, strong)
    fam = families(B)
    abl = {}
    if not holdout:
        y = df["Y"].to_numpy()
        full_p, fam_p, ys = [], {k: [] for k in fam}, []
        only_p = {k: [] for k in fam}
        for v in YEARS:
            tr = is_train & (df["q"].to_numpy() <= 4 * v - 6)
            te = (df["year"] == v).to_numpy() & is_train
            ys.append(y[te])
            full_p.append(an.lgb_fit_predict(df.loc[tr, B], y[tr], df.loc[te, B], cfg))
            for k, cols in fam.items():
                keep = [c for c in B if c not in cols]
                fam_p[k].append(an.lgb_fit_predict(df.loc[tr, keep], y[tr], df.loc[te, keep], cfg))
                only_p[k].append(an.lgb_fit_predict(df.loc[tr, cols], y[tr], df.loc[te, cols], cfg))
        yy = np.concatenate(ys)
        a_full = ap(yy, np.concatenate(full_p))
        abl = {"auprc_full_B": a_full, "auroc_full_B": float(auc(yy, np.concatenate(full_p))),
               "families": {k: {"n_features": len(fam[k]),
                                "auprc_without": ap(yy, np.concatenate(fam_p[k])),
                                "loss_without": a_full - ap(yy, np.concatenate(fam_p[k])),
                                "auprc_alone": ap(yy, np.concatenate(only_p[k])),
                                "auroc_alone": float(auc(yy, np.concatenate(only_p[k])))} for k in fam}}
        print(json.dumps(abl, indent=1))
    name = "design_audit_holdout_exploratory.json" if holdout else "design_audit.json"
    (ROOT / "results" / name).write_text(json.dumps({"config": cfg, "cells": res, "ablation": abl,
                                                      "years": [str(v) for v in years]}, indent=1))
    progress.update("Design audit (exploratory)", len(cells) + 1, len(cells) + 1, "done")


if __name__ == "__main__":
    run("--holdout" in sys.argv)
