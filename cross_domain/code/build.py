"""Cross-domain replication of the MSHA borrowed-text diagnostic on FRA Rail Equipment Accident/Incident
reports (Form 6180.54; data.transportation.gov dataset 85tf-25kj).

Unit = reporting railroad x state (analog of a mine). Origin = calendar quarter t.
Predictor window = reports in quarters t-7..t (as in MSHA). Eligible origins have >=3 narratives in the window.
Outcome Y = at least one casualty accident (any person killed or injured) in quarters t+2..t+4 (as in MSHA).
Sensitivity outcome (OUTCOME=broad): casualty, any hazmat-releasing car, or total reported damage >= $500,000.
Train origins: 2010Q1..2019Q4 (outcomes end 2020Q4). Test origins: 2021Q1..2025Q3 (outcomes end by 2026Q3).
"""
import os, sys, json, re, numpy as np, pandas as pd
RAW = sys.argv[1] if len(sys.argv) > 1 else "/home/user/xd/raw/fra_0.csv"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/user/xd/work"
os.makedirs(OUT, exist_ok=True)

SERIOUS_DAMAGE = 500_000
TRAIN_LAST, TEST_FIRST, TEST_LAST = 2019*4+3, 2021*4+0, 2025*4+2   # q index = year*4 + (quarter-1)

def load_reports(path=RAW):
    d = pd.read_csv(path, low_memory=False)
    d = d.drop_duplicates("reportkey").copy()
    d = d[d.narrative.notna() & d.stateabbr.notna() & d.reportingrailroadcode.notna()]
    dt = pd.to_datetime(d.date)
    d["q"] = dt.dt.year*4 + (dt.dt.month-1)//3
    d["unit"] = d.reportingrailroadcode.astype(str) + "|" + d.stateabbr.astype(str)
    num = lambda c: pd.to_numeric(d[c], errors="coerce").fillna(0)
    d["casualty"] = (num("totalpersonskilled") + num("totalpersonsinjured")) > 0
    d["hazrel"] = num("hazmatreleasedcars") > 0
    d["damage"] = num("totaldamagecost")
    d["serious"] = d.casualty | ((d.hazrel | (d.damage >= SERIOUS_DAMAGE)) if os.environ.get("OUTCOME") == "broad" else False)
    d["derail"] = d.accidenttype.astype(str).str.contains("Derail")
    d["collision"] = d.accidenttype.astype(str).str.contains("collision", case=False)
    d["yard"] = d.tracktype.astype(str).eq("Yard")
    d["main"] = d.tracktype.astype(str).eq("Main")
    d["cause"] = d.primaryaccidentcausecode.astype(str).str[0]
    d["speed"] = num("trainspeed")
    d["rrclass"] = d.reporting_railroad_class.fillna("Not Assigned").replace({"Unassigned": "Not Assigned"})
    d["narrative"] = d.narrative.astype(str)
    return d.reset_index(drop=True)

def unit_quarter(d):
    g = d.groupby(["unit", "q"])
    uq = g.agg(n=("reportkey", "size"), serious=("serious", "sum"), cas=("casualty", "sum"), derail=("derail", "sum"),
               coll=("collision", "sum"), yard=("yard", "sum"), main=("main", "sum"), dmg=("damage", "sum"),
               speed=("speed", "sum"), **{f"c_{c}": ("cause", lambda s, c=c: (s == c).sum()) for c in "HTEMS"}).reset_index()
    return uq

def panel(d):
    uq = unit_quarter(d)
    qmin, qmax = int(d.q.min()), int(d.q.max())
    units = uq.unit.unique()
    full = pd.MultiIndex.from_product([units, range(qmin, qmax+1)], names=["unit", "q"])
    uq = uq.set_index(["unit", "q"]).reindex(full, fill_value=0).reset_index()
    cols = [c for c in uq.columns if c not in ("unit", "q")]
    gr = uq.groupby("unit", sort=False)
    w8 = gr[cols].transform(lambda s: s.rolling(8, min_periods=8).sum())
    w4 = gr[["n", "serious"]].transform(lambda s: s.rolling(4, min_periods=4).sum())
    # Y: any serious in t+2..t+4
    fut = gr["serious"].transform(lambda s: s.shift(-2).rolling(3, min_periods=3).sum().shift(-2))
    P = uq[["unit", "q"]].copy()
    for c in cols: P[f"w8_{c}"] = w8[c]
    P["w4_n"], P["w4_serious"] = w4["n"], w4["serious"]
    P["q_n"] = uq["n"]
    P["Y"] = (fut > 0).astype(float).where(fut.notna())
    P = P[(P.q >= qmin+7) & P.w8_n.ge(3) & P.Y.notna()].copy()
    P["period"] = np.where(P.q <= TRAIN_LAST, "train", np.where((P.q >= TEST_FIRST) & (P.q <= TEST_LAST), "test", "gap"))
    P = P[P.period != "gap"].reset_index(drop=True)
    # structured block B (window t-7..t only)
    n = P.w8_n
    B = pd.DataFrame({"B_log_n_w8": np.log1p(n), "B_log_n_w4": np.log1p(P.w4_n), "B_n_q": P.q_n,
                      "B_serious_w8": P.w8_serious, "B_serious_w4": P.w4_serious, "B_cas_w8": P.w8_cas,
                      "B_share_derail": P.w8_derail/n, "B_share_coll": P.w8_coll/n, "B_share_yard": P.w8_yard/n,
                      "B_share_main": P.w8_main/n, "B_log_dmg_mean": np.log1p(P.w8_dmg/n), "B_speed_mean": P.w8_speed/n,
                      **{f"B_cause_{c}": P[f"w8_c_{c}"]/n for c in "HTEMS"}})
    meta = d.drop_duplicates("unit").set_index("unit")[["rrclass", "stateabbr", "reportingrailroadcode", "district"]]
    P = P.join(meta, on="unit")
    B["B_cat_class"] = P.rrclass.astype("category").cat.codes
    B["B_cat_state"] = P.stateabbr.astype("category").cat.codes
    B["B_qtr"] = P.q % 4
    return pd.concat([P, B], axis=1)

if __name__ == "__main__":
    d = load_reports(); P = panel(d)
    d.to_parquet(f"{OUT}/reports.parquet"); P.to_parquet(f"{OUT}/panel.parquet")
    s = P.groupby("period").agg(rows=("Y", "size"), events=("Y", "sum"), prev=("Y", "mean"), units=("unit", "nunique"))
    print(len(d), "reports;", d.serious.mean().round(3), "serious share"); print(s)
