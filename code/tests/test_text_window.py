"""Smoke and known-answer test for 03_rule_primitives + 06_text_window_features on synthetic text."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


rp, tw = load("rp", "03_rule_primitives.py"), load("tw", "06_text_window_features.py")
rng = np.random.default_rng(1)
SENT = ["EE slipped on wet floor because of mud.", "Miner may have strained back lifting a bag.",
        "Unit 12 truck brake failed as usual, no injury.", "Operator was struck by rock from rib.",
        "Mechanic cut finger on sharp edge of guard while replacing belt.",
        "Employee possibly twisted knee stepping off ladder due to loose rung."]
VOCAB = [f"w{i}" for i in range(300)]
rows = []
for m in range(1, 31):
    for q in range(8000, 8030):
        for _ in range(rng.poisson(2)):
            txt = rng.choice(SENT) + " " + " ".join(rng.choice(VOCAB, 10)) + "."
            rows.append((str(m), q, txt, "C" if m % 2 else "M", "3"))
# mine 99: identical templated narratives every quarter
rows += [("99", q, "EE was injured while performing routine task.", "C", "3") for q in range(8000, 8030)]
nar = pd.DataFrame(rows, columns=["MINE_ID", "q", "text", "COAL_METAL_IND", "SUBUNIT_CD"])
prim, mh, meta = rp.run(nar)
panel = pd.DataFrame([(m, q, "train" if q < 8025 else "holdout") for m in nar["MINE_ID"].unique()
                      for q in range(8007, 8030)], columns=["MINE_ID", "q", "period"])
out = tw.build(nar, prim, mh, panel, train_q_max=8024)
assert out["MINE_ID"].nunique() == 31
r99 = out[out["MINE_ID"] == "99"]
P99 = r99.iloc[-1]
lvl = [c for c in out.columns if c.endswith("_level")]
assert np.isfinite(out[lvl].to_numpy()).all()
# mine 99 is fully templated: its R9 level is far above the quarter mean everywhere and the top value
# in most quarters 
r9 = out.loc[out["MINE_ID"] == "99", "R9_template_level"]
assert (r9 > 1).all(), r9.min()
top = out.loc[out.groupby("q")["R9_template_level"].idxmax(), "MINE_ID"]
assert (top == "99").all(), top.value_counts()
# within-quarter standardization: mean ~0
assert out.groupby("q")["R1_hedge_level"].mean().abs().max() < 1e-9
print("text window test passed:", out.shape)
