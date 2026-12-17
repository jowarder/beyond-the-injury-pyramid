"""Known-answer test for 02_build_panel.py on a tiny synthetic vintage (no MSHA data).

Run: python code/tests/test_panel.py
"""
import importlib.util
import tempfile
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("bp", HERE.parent / "02_build_panel.py")
bp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bp)


def make(d: Path):
    # mine 1 works every quarter 2000Q1-2023Q4; mine 2 only 2010
    prod = [("0000001", y, q, "1000", "10", "3") for y in range(2000, 2024) for q in range(1, 5)]
    prod += [("0000002", 2010, q, "500", "5", "1") for q in range(1, 5)]
    pd.DataFrame(prod, columns=["MINE_ID", "CAL_YR", "CAL_QTR", "HOURS_WORKED", "AVG_EMPLOYEE_CNT",
                                "SUBUNIT_CD"]).astype(str).to_parquet(d / "mines_prod_quarterly.parquet")
    acc = [
        # three non-serious narratives in 2009 (quarters 2009Q2..Q4)
        ("0000001", "04/10/2009", "03", "", "EE slipped on wet floor because mud.", "", ""),
        ("0000001", "08/10/2009", "06", "C1", "Miner possibly strained back lifting.", "", ""),
        ("0000001", "11/10/2009", "00", "", "Unit 12 truck brake failed, no injury.", "", ""),
        # duplicate of the last one (same mine, date, text): dropped
        ("0000001", "11/10/2009", "00", "", "Unit 12 truck brake failed, no injury.", "", ""),
        # serious event 2010Q3 and a same-day sibling (excluded from text)
        ("0000001", "08/15/2010", "02", "", "EE lost finger.", "", ""),
        ("0000001", "08/15/2010", "05", "", "Second EE bruised.", "", ""),
    ]
    pd.DataFrame(acc, columns=["MINE_ID", "ACCIDENT_DT", "DEGREE_INJURY_CD", "CONTRACTOR_ID",
                               "NARRATIVE", "EQUIP_MODEL_NO", "IMMED_NOTIFY_CD"]).to_parquet(d / "accidents.parquet")
    pd.DataFrame([("0000001", "05/01/2009", "12.5")], columns=["MINE_ID", "INSPECTION_BEGIN_DT",
                 "TOTAL_ON_SITE_HOURS"]).to_parquet(d / "inspections.parquet")
    pd.DataFrame([("0000001", "05/02/2009", "Y", "High", "Order", "104(d)(1)", "1000")],
                 columns=["MINE_ID", "VIOLATION_ISSUE_DT", "SIG_SUB", "NEGLIGENCE", "CIT_ORD_SAFE",
                          "SECTION_OF_ACT", "PROPOSED_PENALTY"]).to_parquet(d / "violations.parquet")
    pd.DataFrame([("1", "06/01/2009")], columns=["MINE ID", "VIOLATION DATE ISSUED"]).to_parquet(
        d / "orders_107a.parquet")
    pd.DataFrame([("0000001", "01/01/1990", "01/01/1990"), ("0000001", "03/01/2009", "01/01/1990")],
                 columns=["MINE_ID", "OPERATOR_START_DT", "CONTROLLER_START_DT"]).to_parquet(
        d / "controller_operator_history.parquet")
    pd.DataFrame([("0000001", "C", "Underground", "WV", "Coal")],
                 columns=["MINE_ID", "COAL_METAL_IND", "CURRENT_MINE_TYPE", "STATE",
                          "PRIMARY_CANVASS"]).to_parquet(d / "mines.parquet")


def main():
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        make(d)
        panel, nar = bp.build(bp.Reader(d, with_holdout=False))
    r = panel.set_index(["MINE_ID", "quarter"])
    assert len(nar) == 3, nar                      # duplicate and serious-day sibling removed
    assert panel["period"].isin(["train"]).all()   # 2023 origins are buffer/holdout -> dropped
    assert panel["q"].min() == bp.Q("2001Q4")
    # serious doc in 2010Q3: Y=1 for origins t with t+2<=2010Q3<=t+4  ->  2009Q3, 2009Q4, 2010Q1
    ys = r.loc["1", "Y"]
    assert list(ys[ys == 1].index) == ["2009Q3", "2009Q4", "2010Q1"], ys[ys == 1]
    row = r.loc[("1", "2009Q4")]
    assert row["n_narr_w8"] == 3 and row["eligible_primary"] == 1
    assert row["B_inspections_w8"] == 1 and row["B_insp_hours_w8"] == 12.5
    assert row["B_ss_w8"] == 1 and row["B_high_neg_w8"] == 1 and row["B_s104d_w8"] == 1
    assert row["B_o107a_w8"] == 1 and row["B_operator_change_w8"] == 1
    assert row["B_controller_change_w8"] == 0
    assert row["B_contractor_docs_w8"] == 1 and row["B_deg0304_w8"] == 1
    assert abs(row["B_inj_rate_200k_w8"] - 2 * 2e5 / 8000) < 1e-9   # deg 03 + 06 over 8,000 hours
    assert row["B_q_since_serious"] == 32
    assert r.loc[("1", "2010Q4"), "B_q_since_serious"] == 1
    assert r.loc[("1", "2010Q3"), "eligible_primary"] == 1
    assert r.loc[("1", "2011Q4"), "n_narr_w8"] == 0  # window 2010Q1-2011Q4 holds no eligible text
    print("panel test passed:", len(panel), "origins")


if __name__ == "__main__":
    main()
