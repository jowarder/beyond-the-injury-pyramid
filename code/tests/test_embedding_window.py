"""Synthetic test for 06b: a mine whose text topic shifts between halves gets high E1; a mine far from
its peers gets high E3."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location("ew", Path(__file__).resolve().parents[1] / "06b_embedding_window_features.py")
ew = importlib.util.module_from_spec(spec); spec.loader.exec_module(ew)
ew.progress.update = lambda *a, **k: None
rng = np.random.default_rng(0)
d = 32
base = rng.normal(size=d)
rows, emb = [], []
for m in range(1, 21):
    for q in range(8000, 8016):
        for _ in range(3):
            v = base + rng.normal(scale=1.0, size=d)
            if m == 1 and q >= 8012:          # mine 1: topic shift in the recent half
                v = v + 4 * np.eye(d)[0]
            if m == 2:                        # mine 2: always far from peers
                v = v + 4 * np.eye(d)[1]
            rows.append((str(m), q, "C", "3")); emb.append(v / np.linalg.norm(v))
nar = pd.DataFrame(rows, columns=["MINE_ID", "q", "COAL_METAL_IND", "SUBUNIT_CD"])
panel = pd.DataFrame([(str(m), 8015) for m in range(1, 21)], columns=["MINE_ID", "q"])
out = ew.build(nar, np.array(emb), panel).set_index("MINE_ID")
assert out["E1_excess_drift"].idxmax() == "1", out["E1_excess_drift"]
assert out["E3_peer_level"].idxmax() == "2", out["E3_peer_level"]
assert abs(out["E1_excess_drift"].drop(["1"]).mean()) < 0.5
print("embedding window test passed")
