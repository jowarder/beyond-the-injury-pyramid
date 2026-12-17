"""Paired mine-clustered bootstrap differences (same resamples for both rankings)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from issue4_run import Fast
from issue4_lib import PHASES, HOLD_ORIGINS, pct_ci
pred = pd.read_parquet(sys.argv[1]); out = Path(sys.argv[2]); B = 1000
PAIRS = [("LightGBM B", "Hours worked"), ("LightGBM B", "Logistic, 6 count terms"), ("LightGBM B", "Minor-injury count"),
         ("Logistic, 6 count terms", "Hours worked"), ("LightGBM B+T", "LightGBM B")]
res = {}
for pop in ["FULL", "NARR"]:
    D = pred[(pred.population == pop) & pred.q.isin(HOLD_ORIGINS)].reset_index(drop=True)
    mines = pd.Index(D.MINE_ID.unique()); midx = mines.get_indexer(D.MINE_ID)
    rng = np.random.default_rng(20261216)
    W = np.stack([np.bincount(rng.integers(0, len(mines), len(mines)), minlength=len(mines)) for _ in range(B)])
    designs = {"overlapping": [np.ones(len(D), bool)], "nonoverlap_mean": [D.q.isin(v).to_numpy() for v in PHASES.values()]}
    for a, b in PAIRS:
        if D[a].isna().any() or D[b].isna().any():
            continue
        for dn, masks in designs.items():
            fa = [Fast(D.Y.to_numpy()[m], D[a].to_numpy(float)[m], midx[m]) for m in masks]
            fb = [Fast(D.Y.to_numpy()[m], D[b].to_numpy(float)[m], midx[m]) for m in masks]
            def diff(w):
                ra = [f.metrics(w) for f in fa]; rb = [f.metrics(w) for f in fb]
                return {k: np.mean([x[k] for x in ra]) - np.mean([x[k] for x in rb]) for k in ra[0]}
            pt = diff(np.ones(len(mines), int)); bs = [diff(W[i]) for i in range(B)]
            res.setdefault(pop, {}).setdefault(f"{a} minus {b}", {})[dn] = {
                k: {"est": float(pt[k]), "lo": pct_ci([x[k] for x in bs])[0], "hi": pct_ci([x[k] for x in bs])[1]} for k in ("auroc", "auprc", "top1_lift", "top5_lift")}
(out / "issue4_paired_differences.json").write_text(json.dumps(res, indent=1))
for pop in res:
    for k, v in res[pop].items():
        for dn, m in v.items():
            print(pop, k, dn, {kk: f"{vv['est']:+.3f} ({vv['lo']:+.3f}, {vv['hi']:+.3f})" for kk, vv in m.items() if kk in ("auroc","auprc")})
