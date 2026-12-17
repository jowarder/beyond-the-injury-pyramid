"""Single entry point for reading data files.

Every read appends one row to data/ACCESS_LOG.csv with the UTC time, the file,
its SHA-256 and the current git commit. Files under data/holdout_locked/ are
refused unless data/HOLDOUT_UNLOCKED.txt exists AND is committed in git (the
unlock must itself be part of the audit trail).
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
LOG = DATA / "ACCESS_LOG.csv"
HOLDOUT = DATA / "holdout_locked"
UNLOCK = DATA / "HOLDOUT_UNLOCKED.txt"


def sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "no-commit"


def _unlock_committed() -> bool:
    if not UNLOCK.exists():
        return False
    try:
        out = subprocess.check_output(
            ["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(UNLOCK)],
            text=True, stderr=subprocess.DEVNULL,
        )
        return bool(out.strip())
    except subprocess.CalledProcessError:
        return False


def log_access(path: Path, action: str, note: str = "", actor: str = "script") -> str:
    path = Path(path).resolve()
    digest = sha256(path) if path.is_file() else ""
    new = not LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["timestamp_utc", "actor", "action", "file", "sha256", "git_commit", "note"])
        w.writerow([
            dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
            actor, action, str(path.relative_to(ROOT)).replace("\\", "/"),
            digest, git_commit(), note,
        ])
    return digest


def open_data(path: str | Path, note: str = ""):
    """Return a resolved Path after logging the read and enforcing the holdout lock."""
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    p = p.resolve()
    if HOLDOUT.resolve() in p.parents and not _unlock_committed():
        raise PermissionError(
            "Holdout is locked. It opens only after the OSF deposit is confirmed and "
            "data/HOLDOUT_UNLOCKED.txt is committed."
        )
    log_access(p, "read", note)
    return p


def read_csv(path: str | Path, note: str = "", **kw):
    import pandas as pd
    return pd.read_csv(open_data(path, note), **kw)


def read_parquet(path: str | Path, note: str = "", **kw):
    import pandas as pd
    return pd.read_parquet(open_data(path, note), **kw)
