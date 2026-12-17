"""Tiny progress reporter read by code/progress_monitor.ps1 (results/progress.json)."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results" / "progress.json"

PLAN = [
    "[done] Literature review, frozen plan, data download, holdout locked, panel, rule features",
    "[now ] Small fast embeddings + Rosen comparator (~15 min); LLM check on 200 reports x 3 models",
    "[next] Practice-year models 2019-2022 (~10 min)",
    "[next] Freeze + public time-stamp, unlock, ONE holdout run (~15 min)",
    "[next] Write paper with real numbers (~10 min) - target finish about 5:45 PM",
]


def _read():
    try:
        return json.loads(FILE.read_text())
    except Exception:
        return {"jobs": [], "plan": PLAN}


def update(name: str, done: int, total: int, state: str = "running", note: str = "", started: float | None = None):
    d = _read()
    d["plan"] = PLAN
    eta = ""
    if started and done and total and state == "running":
        secs = (time.time() - started) / done * (total - done)
        eta = f"{secs / 3600:.1f} h" if secs > 5400 else f"{secs / 60:.0f} min"
    job = {"name": name, "done": done, "total": total, "state": state, "eta": eta, "note": note}
    d["jobs"] = [j for j in d["jobs"] if j["name"] != name] + [job]
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(d))
    os.replace(tmp, FILE)
