"""Exploratory follow-ups to Reviewer 2, round 2 (practice years 2019-2022, training data only).

1. Is the text signal reporting volume? Compare volume-only (4 features), volume + T, T-only; mine-clustered
   bootstrap CIs for AUPRC differences.
2. Within-volume check: AUROC of the text-only score inside terciles of the number of narratives.
3. Exposure-only vs full baseline B, and text-only vs volume-only, with bootstrap CIs.
Same fixed LightGBM configuration as the design audit.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
spec = importlib.util.spec_from_file_location("an", ROOT / "code" / "10_analysis.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)
spec = importlib.util.spec_from_file_location("au", ROOT / "code" / "15_design_audit.py")
au = importlib.util.module_from_spec(spec)
spec.loader.exec_module(au)
SEED, YEARS, NB = 20261208, [2019, 2020, 2021, 2022], 1000


def boot_diff(y, a, b, mines, rng):
    um, inv = np.unique(mines, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    st = np.searchsorted(inv[order], np.arange(len(um)))
    en = np.searchsorted(inv[order], np.arange(len(um)), "right")
    d = []
    for _ in range(NB):
        idx = np.concatenate([order[st[j]:en[j]] for j in rng.integers(0, len(um), len(um))])
        if y[idx].sum():
            d.append(ap(y[idx], b[idx]) - ap(y[idx], a[idx]))
    d = np.array(d)
    return {"diff": float(ap(y, b) - ap(y, a)), "ci95": [float(np.quantile(d, .025)), float(np.quantile(d, .975))],
            "share_positive": float((d > 0).mean())}


def main():
    df = an.load(True)
    df = df[df["eligible_primary"] == 1].reset_index(drop=True)
    K = an.blocks(df)
    S = an.model_sets(K)
    B, T = K["B"], [c for c in S["B+T"] if c not in K["B"]]
    fam = au.families(B)
    vol, expo = fam["report volume and length"], fam["exposure"]
    ps = json.loads((ROOT / "results" / "pseudo_holdouts.json").read_text())
    cfg = ps["configs"][int(np.array(ps["cv_auprc"]["B+T"]).mean(1).argmax())]
    sets = {"T_only": T, "volume_only": vol, "volume+T": vol + T, "exposure_only": expo, "B": B,
            "exposure+volume": expo + vol}
    is_train = (df["period"] == "train").to_numpy()
    y = df["Y"].to_numpy()
    P = {k: [] for k in sets}
    ys, ms, nn = [], [], []
    for v in YEARS:
        tr = is_train & (df["q"].to_numpy() <= 4 * v - 6)
        te = is_train & (df["year"] == v).to_numpy()
        ys.append(y[te]); ms.append(df.loc[te, "MINE_ID"].to_numpy()); nn.append(df.loc[te, "n_narr_w8"].to_numpy())
        for k, cols in sets.items():
            P[k].append(an.lgb_fit_predict(df.loc[tr, cols], y[tr], df.loc[te, cols], cfg))
    yy, mm, n8 = np.concatenate(ys), np.concatenate(ms), np.concatenate(nn)
    P = {k: np.concatenate(v) for k, v in P.items()}
    rng = np.random.default_rng(SEED)
    out = {"auprc": {k: ap(yy, p) for k, p in P.items()}, "auroc": {k: float(auc(yy, p)) for k, p in P.items()},
           "base_rate": float(yy.mean()), "events": int(yy.sum()), "n": int(len(yy))}
    out["comparisons"] = {
        "volume_only_minus_T_only": boot_diff(yy, P["T_only"], P["volume_only"], mm, rng),
        "volume+T_minus_volume_only": boot_diff(yy, P["volume_only"], P["volume+T"], mm, rng),
        "B_minus_exposure_only": boot_diff(yy, P["exposure_only"], P["B"], mm, rng),
        "exposure+volume_minus_exposure_only": boot_diff(yy, P["exposure_only"], P["exposure+volume"], mm, rng),
    }
    terc = pd.qcut(pd.Series(n8).rank(method="first"), 3, labels=["low", "mid", "high"]).to_numpy()
    out["within_volume_tercile"] = {}
    for t in ("low", "mid", "high"):
        s = terc == t
        out["within_volume_tercile"][t] = {
            "n": int(s.sum()), "events": int(yy[s].sum()), "narratives_range": [float(n8[s].min()), float(n8[s].max())],
            "auroc_T_only": float(auc(yy[s], P["T_only"][s])), "auroc_volume_only": float(auc(yy[s], P["volume_only"][s])),
            "auroc_exposure_only": float(auc(yy[s], P["exposure_only"][s]))}
    (ROOT / "results" / "round2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
