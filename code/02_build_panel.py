"""Build the mine-quarter forecast panel: origins, outcome, eligibility and baseline block B.

Implements prereg Sections 2.3-2.4, 3.2-3.3, 4.1-4.3.

Quarter index: q = 4*year + (quarter-1). Origin t uses predictor quarters t-7..t, skips t+1,
and the outcome looks at t+2..t+4.

Outputs (data/processed/):
  narratives_eligible.parquet  one row per eligible predictor narrative (MINE_ID, q, DOCUMENT_NO, text, ...)
  panel.parquet                one row per mine-quarter origin with hours > 0 (period, Y, eligibility, B)

Usage:
  python code/02_build_panel.py                  training vintage only (holdout origins get no rows)
  python code/02_build_panel.py --with-holdout   after the unlock: adds data/holdout_locked/<table>_holdout.parquet
  python code/02_build_panel.py --test-dir DIR   synthetic parquet files in DIR (no logging, for tests)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402

SERIOUS = {"01", "02"}
NONSERIOUS = {"00", "03", "04", "05", "06", "10"}
DEG_GROUPS = {"deg00": {"00"}, "deg0304": {"03", "04"}, "deg0506": {"05", "06"}, "deg10": {"10"}}
INJURY_NONFATAL = {"03", "04", "05", "06", "10"}


def qidx(year, quarter):
    return 4 * np.asarray(year, dtype="int64") + np.asarray(quarter, dtype="int64") - 1


def q_of_date(d: pd.Series) -> pd.Series:
    return pd.Series(qidx(d.dt.year.fillna(0), d.dt.quarter.fillna(1)), index=d.index).where(d.notna())


def qlabel(q):
    q = int(q)
    return f"{q // 4}Q{q % 4 + 1}"


Q = lambda s: qidx(int(s[:4]), int(s[-1]))  # noqa: E731
TRAIN = (Q("2001Q4"), Q("2022Q4"))
BUFFER = (Q("2023Q1"), Q("2023Q2"))
HOLD = (Q("2023Q3"), Q("2024Q4"))


def clean_id(s: pd.Series) -> pd.Series:
    s = s.astype("string").str.strip().str.strip('"').str.strip()
    return s.str.lstrip("0").replace("", pd.NA)


def clean_code(s: pd.Series, width=2) -> pd.Series:
    s = s.astype("string").str.strip().str.strip('"').str.strip()
    num = pd.to_numeric(s, errors="coerce")
    return num.astype("Int64").astype("string").str.zfill(width).where(num.notna(), s)


def to_date(s: pd.Series, fmt="%m/%d/%Y") -> pd.Series:
    s = s.astype("string").str.strip().str.strip('"')
    d = pd.to_datetime(s, format=fmt, errors="coerce")
    if d.isna().mean() > 0.5:  # fall back for files written in another format
        d = pd.to_datetime(s, format="mixed", errors="coerce")
    return d


class Reader:
    def __init__(self, test_dir: Path | None, with_holdout: bool):
        self.test_dir, self.with_holdout = test_dir, with_holdout

    def __call__(self, table: str) -> pd.DataFrame:
        if self.test_dir:
            return pd.read_parquet(self.test_dir / f"{table}.parquet")
        df = loader.read_parquet(f"data/raw/{table}.parquet", note="02_build_panel")
        if self.with_holdout:
            hp = ROOT / "data" / "holdout_locked" / f"{table}_holdout.parquet"
            if hp.exists():
                df = pd.concat([df, loader.read_parquet(hp, note="02_build_panel holdout")],
                               ignore_index=True)
        return df


# ---------------------------------------------------------------- dense mine x quarter arrays
class Grid:
    """Dense arrays over mines x quarters for fast trailing-window sums."""

    def __init__(self, mines, q0, q1):
        self.mines = pd.Index(sorted(mines))
        self.q0, self.q1 = q0, q1
        self.nq = q1 - q0 + 1

    def array(self, mine, q, w=None) -> np.ndarray:
        a = np.zeros((len(self.mines), self.nq), dtype="float64")
        i = self.mines.get_indexer(mine)
        j = np.asarray(q, dtype="int64") - self.q0
        ok = (i >= 0) & (j >= 0) & (j < self.nq)
        np.add.at(a, (i[ok], j[ok]), 1.0 if w is None else np.asarray(w, dtype="float64")[ok])
        return a

    @staticmethod
    def trailing(a: np.ndarray, w: int) -> np.ndarray:
        """Sum over quarters t-w+1..t (zeros before the grid start)."""
        cs = np.cumsum(np.pad(a, ((0, 0), (1, 0))), axis=1)
        out = cs[:, 1:].copy()
        out[:, w:] -= cs[:, 1:-w] if w < a.shape[1] else 0
        return out

    @staticmethod
    def leading(a: np.ndarray, lo: int, hi: int) -> np.ndarray:
        """Sum over quarters t+lo..t+hi (zeros past the grid end)."""
        cs = np.cumsum(np.pad(a, ((0, 0), (1, hi + 1))), axis=1)  # cs[:, k] = sum a[:, :k]
        n = a.shape[1]
        idx = np.arange(n)
        return cs[:, idx + hi + 1] - cs[:, idx + lo]

    def take(self, a: np.ndarray, mine_i, q) -> np.ndarray:
        return a[mine_i, np.asarray(q) - self.q0]


# ---------------------------------------------------------------- main build
def build(read: Reader):
    # -- production / exposure
    prod = read("mines_prod_quarterly")
    prod["MINE_ID"] = clean_id(prod["MINE_ID"])
    prod["q"] = qidx(pd.to_numeric(prod["CAL_YR"]), pd.to_numeric(prod["CAL_QTR"]))
    prod["HOURS_WORKED"] = pd.to_numeric(prod["HOURS_WORKED"], errors="coerce").fillna(0)
    prod["AVG_EMPLOYEE_CNT"] = pd.to_numeric(prod["AVG_EMPLOYEE_CNT"], errors="coerce").fillna(0)
    prod["SUBUNIT_CD"] = clean_code(prod["SUBUNIT_CD"])
    mq = prod.groupby(["MINE_ID", "q"], as_index=False).agg(
        hours=("HOURS_WORKED", "sum"), employees=("AVG_EMPLOYEE_CNT", "sum"))

    # -- accidents
    acc = read("accidents")
    acc["MINE_ID"] = clean_id(acc["MINE_ID"])
    acc["deg"] = clean_code(acc["DEGREE_INJURY_CD"])
    acc["date"] = to_date(acc["ACCIDENT_DT"])
    acc["q"] = q_of_date(acc["date"])
    acc = acc[acc["MINE_ID"].notna() & acc["q"].notna()].copy()
    acc["q"] = acc["q"].astype("int64")
    acc["contractor"] = clean_id(acc["CONTRACTOR_ID"]).notna()
    acc["text"] = acc["NARRATIVE"].astype("string").fillna("").str.strip().str.strip('"').str.strip()

    q0 = int(min(mq["q"].min(), acc["q"].min()))
    q1 = int(max(mq["q"].max(), acc["q"].max())) + 5
    grid = Grid(set(mq["MINE_ID"]) | set(acc["MINE_ID"]), q0, q1)

    # -- eligible predictor narratives (leakage rules 4.2)
    serious = acc[acc["deg"].isin(SERIOUS)]
    sib = set(zip(serious["MINE_ID"], serious["date"]))
    nar = acc[acc["deg"].isin(NONSERIOUS) & (acc["text"].str.len() > 0)].copy()
    nar = nar[[(m, d) not in sib for m, d in zip(nar["MINE_ID"], nar["date"])]]
    nar = nar.drop_duplicates(["MINE_ID", "date", "text"])
    keep = ["MINE_ID", "q", "date", "DOCUMENT_NO", "deg", "contractor", "text",
            "EQUIP_MODEL_NO", "COAL_METAL_IND", "SUBUNIT_CD"]
    nar = nar[[c for c in keep if c in nar.columns]].reset_index(drop=True)

    # -- arrays
    A = {}
    A["hours"] = grid.array(mq["MINE_ID"], mq["q"], mq["hours"])
    A["employees"] = grid.array(mq["MINE_ID"], mq["q"], mq["employees"])
    A["serious"] = grid.array(serious["MINE_ID"], serious["q"])
    A["fatal"] = grid.array(acc.loc[acc["deg"] == "01", "MINE_ID"], acc.loc[acc["deg"] == "01", "q"])
    for g, codes in DEG_GROUPS.items():
        s = acc[acc["deg"].isin(codes)]
        A[g] = grid.array(s["MINE_ID"], s["q"])
    s = acc[acc["deg"].isin(INJURY_NONFATAL)]
    A["inj_nonfatal"] = grid.array(s["MINE_ID"], s["q"])
    s = acc[acc["contractor"]]
    A["contractor_docs"] = grid.array(s["MINE_ID"], s["q"])
    A["n_narr"] = grid.array(nar["MINE_ID"], nar["q"])
    A["narr_chars"] = grid.array(nar["MINE_ID"], nar["q"], nar["text"].str.len())
    if "IMMED_NOTIFY_CD" in acc.columns:
        im = pd.to_numeric(acc["IMMED_NOTIFY_CD"].astype("string").str.strip('"'), errors="coerce")
        s = acc[im.between(1, 12)]
        A["immed"] = grid.array(s["MINE_ID"], s["q"])

    # serious documents on distinct dates (cluster outcome)
    sd = serious.drop_duplicates(["MINE_ID", "date"])
    A["serious_dates"] = grid.array(sd["MINE_ID"], sd["q"])

    # -- inspections
    ins = read("inspections")
    ins["MINE_ID"] = clean_id(ins["MINE_ID"])
    ins["q"] = q_of_date(to_date(ins["INSPECTION_BEGIN_DT"]))
    ins = ins[ins["MINE_ID"].notna() & ins["q"].notna()]
    A["inspections"] = grid.array(ins["MINE_ID"], ins["q"].astype("int64"))
    A["insp_hours"] = grid.array(ins["MINE_ID"], ins["q"].astype("int64"),
                                 pd.to_numeric(ins[next(c for c in ins.columns if "TOTAL_ON_SITE_HOURS" in c and "TRAINEE" not in c)], errors="coerce").fillna(0))

    # -- violations
    vio = read("violations")
    vio["MINE_ID"] = clean_id(vio["MINE_ID"])
    vio["q"] = q_of_date(to_date(vio["VIOLATION_ISSUE_DT"]))
    vio = vio[vio["MINE_ID"].notna() & vio["q"].notna()].copy()
    vio["q"] = vio["q"].astype("int64")
    up = lambda c: (vio[c].astype("string").str.strip().str.strip('"').str.upper().fillna("")  # noqa: E731
                     if c in vio.columns else pd.Series("", index=vio.index))
    A["violations"] = grid.array(vio["MINE_ID"], vio["q"])
    m = up("SIG_SUB").str.strip().eq("Y")
    A["ss"] = grid.array(vio.loc[m, "MINE_ID"], vio.loc[m, "q"])
    m = up("NEGLIGENCE").str.contains("HIGH|RECKLESS", regex=True)
    A["high_neg"] = grid.array(vio.loc[m, "MINE_ID"], vio.loc[m, "q"])
    m = up("CIT_ORD_SAFE").str.contains("ORDER")
    A["orders"] = grid.array(vio.loc[m, "MINE_ID"], vio.loc[m, "q"])
    sec = up("SECTION_OF_ACT") + " " + up("SECTION_OF_ACT_1") + " " + up("SECTION_OF_ACT_2")
    for tag, pat in {"s104b": r"104\s*\(?B\)?", "s104d": r"104\s*\(?D"}.items():
        m = sec.str.contains(pat, regex=True)
        A[tag] = grid.array(vio.loc[m, "MINE_ID"], vio.loc[m, "q"])
    A["penalty"] = grid.array(vio["MINE_ID"], vio["q"],
                              pd.to_numeric(vio["PROPOSED_PENALTY"], errors="coerce").fillna(0))

    # -- 107(a) orders
    o = read("orders_107a")
    o.columns = [c.strip() for c in o.columns]
    o["MINE_ID"] = clean_id(o["MINE ID"])
    o["q"] = q_of_date(to_date(o["VIOLATION DATE ISSUED"], fmt="%m/%d/%Y"))
    o = o[o["MINE_ID"].notna() & o["q"].notna()]
    A["o107a"] = grid.array(o["MINE_ID"], o["q"].astype("int64"))

    # -- ownership changes (a start date after the mine's first recorded start)
    coh = read("controller_operator_history")
    coh["MINE_ID"] = clean_id(coh["MINE_ID"])
    for kind in ("OPERATOR", "CONTROLLER"):
        d = coh[["MINE_ID", f"{kind}_START_DT"]].copy()
        d["date"] = to_date(d[f"{kind}_START_DT"])
        d = d.dropna().drop_duplicates(["MINE_ID", "date"])
        first = d.groupby("MINE_ID")["date"].transform("min")
        d = d[d["date"] > first]
        A[f"{kind.lower()}_change"] = grid.array(d["MINE_ID"], q_of_date(d["date"]).astype("int64"))

    # -- origins: mine-quarters with hours > 0 in the training, buffer or holdout ranges
    org = mq[(mq["hours"] > 0) & mq["q"].between(TRAIN[0], HOLD[1])].copy()
    org["period"] = np.select(
        [org["q"].between(*TRAIN), org["q"].between(*BUFFER), org["q"].between(*HOLD)],
        ["train", "buffer", "holdout"], "other")
    org = org[org["period"] != "buffer"]
    if not read.with_holdout:  # outcomes and predictors for these origins sit in the locked files
        org = org[org["period"] != "holdout"]
    mi = grid.mines.get_indexer(org["MINE_ID"])
    t = org["q"].to_numpy()
    tk = lambda a: grid.take(a, mi, t)  # noqa: E731

    out = pd.DataFrame({"MINE_ID": org["MINE_ID"].to_numpy(), "q": t,
                        "quarter": [qlabel(x) for x in t], "period": org["period"].to_numpy(),
                        "year": t // 4})

    # outcomes
    out["Y"] = (tk(Grid.leading(A["serious"], 2, 4)) > 0).astype("int8")
    out["Y_fatal"] = (tk(Grid.leading(A["fatal"], 2, 4)) > 0).astype("int8")
    out["Y_cluster"] = (tk(Grid.leading(A["serious_dates"], 1, 4)) >= 2).astype("int8")
    # exploratory outcomes for the design audit (added after the confirmatory run; docs/AUDIT.md)
    out["Y_nogap"] = (tk(Grid.leading(A["serious"], 1, 3)) > 0).astype("int8")
    out["Y_concurrent"] = (tk(Grid.trailing(A["serious"], 4)) > 0).astype("int8")
    if "immed" in A:
        out["Y_immed"] = (tk(Grid.leading(A["immed"], 2, 4)) > 0).astype("int8")

    # eligibility
    out["n_narr_w8"] = tk(Grid.trailing(A["n_narr"], 8))
    out["eligible_primary"] = (out["n_narr_w8"] >= 3).astype("int8")

    # baseline B on two windows
    for w in (8, 4):
        T = lambda k: tk(Grid.trailing(A[k], w))  # noqa: E731
        hrs = T("hours")
        b = {
            "log_hours": np.log1p(hrs),
            "employees": T("employees") / w,
            "deg00": T("deg00"), "deg0304": T("deg0304"), "deg0506": T("deg0506"), "deg10": T("deg10"),
            "inj_rate_200k": np.where(hrs > 0, T("inj_nonfatal") * 2e5 / np.maximum(hrs, 1), 0.0),
            "serious": T("serious"),
            "contractor_docs": T("contractor_docs"),
            "inspections": T("inspections"), "insp_hours": T("insp_hours"),
            "violations": T("violations"),
            "viol_per_insp": T("violations") / np.maximum(T("inspections"), 1),
            "ss": T("ss"), "ss_rate": T("ss") / np.maximum(T("violations"), 1),
            "high_neg": T("high_neg"), "orders": T("orders"),
            "s104b": T("s104b"), "s104d": T("s104d"), "o107a": T("o107a"),
            "log_penalty": np.log1p(T("penalty")),
            "operator_change": (T("operator_change") > 0).astype("int8"),
            "controller_change": (T("controller_change") > 0).astype("int8"),
            "n_narr": T("n_narr"),
            "narr_mean_chars": T("narr_chars") / np.maximum(T("n_narr"), 1),
        }
        for k, v in b.items():
            out[f"B_{k}_w{w}"] = v

    # quarters since last serious document (capped at 32) and mine age proxy
    ser, hrs = A["serious"] > 0, A["hours"] > 0
    out["B_q_since_serious"] = _since_last(ser, cap=32)[mi, t - grid.q0]
    out["B_mine_age_q"] = _since_first(hrs)[mi, t - grid.q0]
    out["B_year"] = out["year"]

    # subunit mix over the 8-quarter window (share of hours by subunit)
    for sub, g in prod[prod["HOURS_WORKED"] > 0].groupby("SUBUNIT_CD"):
        a = Grid.trailing(grid.array(g["MINE_ID"], g["q"], g["HOURS_WORKED"]), 8)
        tot = tk(Grid.trailing(A["hours"], 8))
        out[f"B_sub{sub}_share"] = np.where(tot > 0, tk(a) / np.maximum(tot, 1), 0.0)

    # static mine descriptors
    mines = read("mines")
    mines["MINE_ID"] = clean_id(mines["MINE_ID"])
    mines = mines.drop_duplicates("MINE_ID")
    for c in ["COAL_METAL_IND", "CURRENT_MINE_TYPE", "STATE", "PRIMARY_CANVASS"]:
        if c in mines.columns:
            mp = mines.set_index("MINE_ID")[c].astype("string").str.strip().str.strip('"')
            out[f"B_cat_{c}"] = out["MINE_ID"].map(mp).fillna("missing").astype("category")
    return out, nar


def _since_last(ev: np.ndarray, cap: int) -> np.ndarray:
    """Quarters since the most recent event at or before t (cap if none)."""
    n = ev.shape[1]
    idx = np.where(ev, np.arange(n)[None, :], -10_000)
    last = np.maximum.accumulate(idx, axis=1)
    return np.minimum(np.arange(n)[None, :] - last, cap)


def _since_first(pos: np.ndarray) -> np.ndarray:
    n = pos.shape[1]
    first = np.where(pos.any(1), pos.argmax(1), n)
    return np.maximum(np.arange(n)[None, :] - first[:, None] + 1, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-holdout", action="store_true")
    ap.add_argument("--test-dir", type=Path)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    a = ap.parse_args()
    panel, nar = build(Reader(a.test_dir, a.with_holdout))
    a.out_dir.mkdir(parents=True, exist_ok=True)
    panel.to_parquet(a.out_dir / "panel.parquet", index=False)
    nar.to_parquet(a.out_dir / "narratives_eligible.parquet", index=False)
    print(panel.groupby("period").agg(rows=("Y", "size"), Y_rate=("Y", "mean"),
                                      primary=("eligible_primary", "sum")))
    print("eligible narratives:", len(nar))


if __name__ == "__main__":
    main()
