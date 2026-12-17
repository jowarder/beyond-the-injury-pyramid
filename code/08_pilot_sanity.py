"""Pilot sanity summary of the rule-based text features on TRAINING data only.

Prevalence gate (prereg 4.6), feature distributions, correlations with baseline volume, and descriptive
univariate AUPRC of each feature for the primary outcome among primary-population training origins.
Output: results/pilot_sanity.md and results/pilot_sanity.json
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402

prim = loader.read_parquet("data/processed/doc_rules.parquet", note="08_pilot_sanity")
panel = loader.read_parquet("data/processed/panel.parquet", note="08_pilot_sanity")
tr = loader.read_parquet("data/processed/text_R.parquet", note="08_pilot_sanity")

prev = {
    "R1 hedge (share of reports with >=1)": (prim["n_hedge"] > 0).mean(),
    "R2 numeric token": (prim["n_num"] > 0).mean(),
    "R2 entity": (prim["n_ent"] > 0).mean(),
    "R2 equipment regex": (prim["n_equip"] > 0).mean(),
    "R3 passive clause": (prim["n_passive"] > 0).mean(),
    "R4 human agent subject": prim["agency"].mean(),
    "R5 causal connective": (prim["n_causal"] > 0).mean(),
    "R6 normalization marker": (prim["n_normal"] > 0).mean(),
}
gate = {k: {"prevalence": round(float(v), 4), "passes_1pct_gate": bool(v >= 0.01)} for k, v in prev.items()}

df = panel[(panel["period"] == "train") & (panel["eligible_primary"] == 1)].merge(tr, on=["MINE_ID", "q"], how="left")
y = df["Y"].to_numpy()
feats = [c for c in tr.columns if c.startswith("R") and (c.endswith("_level") or c.endswith("_drift"))]
uni = {}
for c in feats + ["B_n_narr_w8", "B_serious_w8", "B_ss_w8", "B_log_hours_w8"]:
    x = df[c].fillna(0).to_numpy()
    uni[c] = {"auroc": round(float(roc_auc_score(y, x)), 4), "auprc": round(float(average_precision_score(y, x)), 4),
              "spearman_with_log_hours": round(float(pd.Series(x).corr(df["B_log_hours_w8"], method="spearman")), 3)}
res = {"n_reports": len(prim), "n_primary_train_origins": len(df), "events": int(y.sum()),
       "base_rate": round(float(y.mean()), 5), "prevalence_gate": gate, "univariate": uni}
Path(ROOT / "results" / "pilot_sanity.json").write_text(json.dumps(res, indent=1))

L = ["# Pilot sanity summary (training data only)", "",
     f"Reports: {len(prim):,}. Primary-population training origins: {len(df):,}; events: {int(y.sum()):,}; "
     f"base rate {y.mean():.4f} (AUPRC of a random score).", "", "## Prevalence gate (>= 1% of reports)", "",
     "| Feature | Prevalence | Passes |", "| --- | --- | --- |"]
L += [f"| {k} | {v['prevalence']:.3f} | {'yes' if v['passes_1pct_gate'] else 'no'} |" for k, v in gate.items()]
L += ["", "## Univariate association with the primary outcome (descriptive, not a test)", "",
      "| Feature | AUROC | AUPRC | Spearman with log hours |", "| --- | --- | --- | --- |"]
L += [f"| {k} | {v['auroc']:.3f} | {v['auprc']:.4f} | {v['spearman_with_log_hours']:.2f} |"
      for k, v in sorted(uni.items(), key=lambda kv: -abs(kv[1]['auroc'] - 0.5))]
Path(ROOT / "results" / "pilot_sanity.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("\n".join(L))
