"""Download every MSHA file once, hash it, and split off the 2024+ holdout into the locked folder.

Runs only after the Stage 1 pre-registration is frozen: git tag `prereg-stage1` must exist.

Steps
1. Download each zip from MSHA Open Government Data; record SHA-256, bytes, time and URL in
   data/MANIFEST.csv (the frozen vintage).
2. Read each table as text (pipe-delimited) and split rows by their date field:
   rows dated before 2024-01-01 -> data/raw/<table>.parquet (training vintage);
   rows dated 2024-01-01 or later, or undated -> data/holdout_locked/<table>_holdout.parquet.
3. Move the original zips (which also hold holdout rows) into data/holdout_locked/zips/.
   The SHA-256 of every holdout file goes into results/download_lock_summary.json (committed), so any
   later change is detectable. code/loader.py refuses to read data/holdout_locked/ until
   data/HOLDOUT_UNLOCKED.txt is committed (code-and-git lock; prereg Section 6.3).

Usage: python code/01_download_and_lock.py [--dry-run DIR]
--dry-run DIR runs steps 2-3 on synthetic zips in DIR (for testing; touches no MSHA data).
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from loader import log_access, sha256  # noqa: E402

BASE = "https://arlweb.msha.gov/OpenGovernmentData/DataSets/"
CUTOFF = pd.Timestamp("2024-01-01")

# table -> (zip name, date column or ("year", col), date format)
TABLES = {
    "accidents": ("Accidents.zip", "ACCIDENT_DT", "%m/%d/%Y"),
    "violations": ("Violations.zip", "VIOLATION_ISSUE_DT", "%m/%d/%Y"),
    "inspections": ("Inspections.zip", "INSPECTION_BEGIN_DT", "%m/%d/%Y"),
    "mines_prod_quarterly": ("MinesProdQuarterly.zip", ("year", "CAL_YR"), None),
    "orders_107a": ("OrdersIssued.zip", "VIOLATION DATE ISSUED", None),
    "controller_operator_history": ("ControllerOperatorHistory.zip", None, None),
    "mines": ("Mines.zip", None, None),
}
# Tables with no event date are static descriptors; they are kept whole in data/raw.
# Mines holds current attributes only (state, type, commodity); no 2024+ outcome information is used.


def git_tracked(path: Path) -> bool:
    try:
        subprocess.check_output(["git", "-C", str(ROOT), "ls-files", "--error-unmatch", str(path)],
                                stderr=subprocess.DEVNULL)
        return True
    except subprocess.CalledProcessError:
        return False


def download(zipname: str, dest: Path) -> Path:
    url = BASE + zipname
    out = dest / zipname
    with requests.get(url, stream=True, timeout=600, headers={"User-Agent": "Mozilla/5.0"}) as r:
        r.raise_for_status()
        with open(out, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    digest = sha256(out)
    with open(ROOT / "data" / "MANIFEST.csv", "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow([zipname, digest, out.stat().st_size,
                                dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), url])
    log_access(out, "download", note=url)
    return out


def read_zip_table(zpath: Path) -> pd.DataFrame:
    with zipfile.ZipFile(zpath) as z:
        names = [n for n in z.namelist() if n.lower().endswith((".txt", ".csv"))]
        assert len(names) == 1, f"{zpath.name}: expected one table, found {names}"
        raw = z.read(names[0])
    text = raw.decode("latin-1")
    # Some files (107(a) orders) start with report-title lines; the header is the first line with the
    # modal number of field separators.
    lines = text.splitlines()
    counts = [ln.count("|") for ln in lines[:2000]]
    modal = max(set(counts), key=counts.count)
    start = next(i for i, c in enumerate(counts) if c == modal)
    if start:
        print(f"  {zpath.name}: skipped {start} title line(s) before the header")
        text = "\n".join(lines[start:])
    df = pd.read_csv(io.StringIO(text), sep="|", dtype=str, keep_default_na=False, na_values=[""],
                     quoting=csv.QUOTE_NONE, on_bad_lines="warn")
    df.columns = [c.strip().strip('"').upper() for c in df.columns]
    return df


def split(df: pd.DataFrame, datecol, fmt):
    if datecol is None:
        return df, df.iloc[0:0]
    if isinstance(datecol, tuple):
        yr = pd.to_numeric(df[datecol[1]], errors="coerce")
        hold = yr >= CUTOFF.year
    else:
        d = pd.to_datetime(df[datecol].str.strip().str.strip('"'), format=fmt, errors="coerce")
        hold = d >= CUTOFF
        n_bad = int(d.isna().sum())
        if n_bad > 0.05 * len(df):
            raise SystemExit(f"Stopped: {n_bad}/{len(df)} rows have unparseable {datecol}; "
                             "fix the date format before splitting.")
        if n_bad:
            print(f"  {n_bad} rows with unparseable {datecol}: kept OUT of training (sent to holdout)")
            hold = hold | d.isna()  # conservative: an undated row could be a holdout row
    return df[~hold], df[hold]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", type=Path, default=None)
    a = ap.parse_args()

    raw = ROOT / "data" / "raw"
    hold = ROOT / "data" / "holdout_locked"
    if a.dry_run:
        raw, hold = a.dry_run / "raw", a.dry_run / "holdout_locked"
    else:
        tags = subprocess.check_output(["git", "-C", str(ROOT), "tag", "--list", "prereg-stage1"], text=True)
        if "prereg-stage1" not in tags:
            sys.exit("Stopped: the pre-registration is not frozen (git tag prereg-stage1 missing).")
    raw.mkdir(parents=True, exist_ok=True)
    (hold / "zips").mkdir(parents=True, exist_ok=True)

    zdir = (a.dry_run if a.dry_run else ROOT / "data" / "_download_tmp")
    zdir.mkdir(parents=True, exist_ok=True)
    summary = {"cutoff": str(CUTOFF.date()), "tables": {}, "holdout_files": {}}
    for table, (zname, datecol, fmt) in TABLES.items():
        if not a.dry_run and (raw / f"{table}.parquet").exists() and (hold / "zips" / zname).exists():
            print("already split (resume):", table)
            summary["tables"][table] = {"resumed": True, "zip_sha256": sha256(hold / "zips" / zname),
                                        "train_sha256": sha256(raw / f"{table}.parquet")}
            summary["holdout_files"]["zips/" + zname] = summary["tables"][table]["zip_sha256"]
            hp = hold / f"{table}_holdout.parquet"
            if hp.exists():
                summary["holdout_files"][hp.name] = sha256(hp)
            continue
        if a.dry_run or (zdir / zname).exists():   # resume: already downloaded and in MANIFEST
            zpath = zdir / zname
        else:
            zpath = download(zname, zdir)
        if not zpath.exists():
            print("skip (missing)", zname); continue
        df = read_zip_table(zpath)
        tr, ho = split(df, datecol, fmt)
        tr.to_parquet(raw / f"{table}.parquet", index=False)
        summary["tables"][table] = {"rows_total": len(df), "rows_train": len(tr), "rows_holdout": len(ho),
                                    "train_sha256": sha256(raw / f"{table}.parquet"),
                                    "zip_sha256": sha256(zpath), "columns": list(df.columns)}
        if len(ho):
            hp = hold / f"{table}_holdout.parquet"
            ho.to_parquet(hp, index=False)
            summary["holdout_files"][hp.name] = sha256(hp)
        dest = hold / "zips" / zname
        shutil.move(str(zpath), dest)
        summary["holdout_files"]["zips/" + zname] = summary["tables"][table]["zip_sha256"]
        print(table, {k: v for k, v in summary["tables"][table].items() if k != "columns"})
        del df, tr, ho
    if not a.dry_run:
        shutil.rmtree(zdir, ignore_errors=True)
    (ROOT / "results" if not a.dry_run else a.dry_run).joinpath("download_lock_summary.json").write_text(
        json.dumps(summary, indent=1))

if __name__ == "__main__":
    main()
