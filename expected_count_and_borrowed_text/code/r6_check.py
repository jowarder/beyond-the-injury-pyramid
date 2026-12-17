import numpy as np, pandas as pd, time
from r6 import *
t0=time.time()
panel = pd.read_parquet(D+"panel.parquet", columns=["MINE_ID","q","period"])
R = pd.read_parquet(D+"text_R.parquet", columns=["MINE_ID","q","R6_normal_level","R6_normal_drift"])
tq = int(panel.loc[panel.period=="train","q"].max())
f = r6_features(load_docs(), panel[["MINE_ID","q"]].drop_duplicates(), tq)
m = R.merge(f, on=["MINE_ID","q"], suffixes=("","_re"))
print(len(R), len(f), len(m), time.time()-t0)
for c in ("R6_normal_level","R6_normal_drift"):
    print(c, np.corrcoef(m[c], m[c+"_re"])[0,1], np.abs(m[c]-m[c+"_re"]).max())
