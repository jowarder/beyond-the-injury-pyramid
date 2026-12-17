"""Check that the ported scorer in 05c matches the toolkit's own top_k + weighted_average kernels."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "external" / "DynamicNarrativeClimateToolkit" / "dynclim" / "features" / "safety"))
import vectorized_scorer as vs  # noqa: E402  (toolkit code, imported only for this check)

spec = importlib.util.spec_from_file_location("rc", ROOT / "code" / "05c_rosen_climate.py")
rc = importlib.util.module_from_spec(spec); spec.loader.exec_module(rc)
rng = np.random.default_rng(0)
dom = np.repeat(["A", "B", "C"], [4, 3, 5])
for S in (1, 2, 3, 6):
    sims = rng.uniform(-0.2, 0.9, (S, len(dom))).astype(np.float32)
    sent = rng.uniform(-1, 1, S).astype(np.float32)
    mine, doms = rc.report_scores(sims, sent, dom)
    s_t = torch.from_numpy(sims)[None]; m_t = torch.from_numpy(sent)[None, :, None].expand(1, S, len(dom))
    valid = torch.ones((1, S, len(dom)), dtype=torch.bool)
    sel = vs._select_topk(s_t, valid, 3)
    sent_sig, strength = vs._wa_composite(s_t, m_t, sel)
    final = (sent_sig * strength).numpy()[0]
    ref = np.mean([final[dom == d].mean() for d in ["A", "B", "C"]])
    assert abs(ref - mine) < 1e-5, (S, ref, mine)
print("rosen port matches toolkit kernels")
