import time, numpy as np
from common import *
df = load(True); B, T = blocks(df)
print(len(B), len(T), df[B].dtypes.value_counts())
df = df[df.eligible_primary==1].reset_index(drop=True)
tr = (df.period=="train").to_numpy(); te = (df.period=="holdout").to_numpy(); y = df.Y.to_numpy()
cB, cT = best_cfg("B"), best_cfg("B+T"); print(cB, cT)
t0=time.time(); pb = lgb_fit_predict(df.loc[tr,B], y[tr], df.loc[te,B], cB); t1=time.time()
pt = lgb_fit_predict(df.loc[tr,B+T], y[tr], df.loc[te,B+T], cT); t2=time.time()
print(tr.sum(), te.sum(), y[te].sum(), ap(y[te],pb), ap(y[te],pt), t1-t0, t2-t1)
