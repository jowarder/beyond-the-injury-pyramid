import pandas as pd, numpy as np
acc=pd.read_parquet('acc_all.parquet')
acc=acc[acc.date.notna()]
qend=lambda d: (d.dt.to_period('Q').dt.end_time.dt.normalize())
acc['qend']=qend(acc.date)
# share of records in a mine-window that were not yet received at end of the accident quarter (+k quarters)
for k in [0,1,2,4]:
    cut=acc.qend+pd.offsets.QuarterEnd(k) if k else acc.qend
    print('received after end of accident quarter +',k,'q:', round((acc.recv>cut).mean(),4))
# predictor window t-7..t: a record from quarter s is "late" for origin t if recv > end of t. Average over the 8 positions
late=[]
for j in range(8):
    cut=acc.qend+pd.offsets.QuarterEnd(j) if j else acc.qend
    late.append((acc.recv>cut).mean())
print('avg share of window records unseen at end of t (strict):', np.mean(late))
late=[(acc.recv>(acc.qend+pd.offsets.QuarterEnd(j+1))).mean() for j in range(8)]
print('avg share unseen at end of t+1 (buffer):', np.mean(late))
ser=acc[acc.DEGREE_INJURY_CD.isin(['01','02'])]
print('serious: received after quarter end:', (ser.recv>ser.qend).mean(), ' deg02 closed after qend:', (ser[ser.DEGREE_INJURY_CD=='02'].closed>ser[ser.DEGREE_INJURY_CD=='02'].qend).mean())
inj=acc[acc.DEGREE_INJURY_CD.isin(['02','03','04','05','06','10'])]
print('injuries 02-06,10: share whose closing doc arrived after end of accident quarter:', ((inj.closed>inj.qend)).mean(), ' after +4q:', (inj.closed>inj.qend+pd.offsets.QuarterEnd(4)).mean())
# by year
g=acc.groupby('yr')
t=pd.DataFrame({'n':g.size(),'deg01':g.apply(lambda d:(d.DEGREE_INJURY_CD=='01').sum()),'deg02':g.apply(lambda d:(d.DEGREE_INJURY_CD=='02').sum()),
 'deg02_per1000inj':g.apply(lambda d:1000*(d.DEGREE_INJURY_CD=='02').sum()/d.DEGREE_INJURY_CD.isin(['02','03','04','05','06','10']).sum()),
 'closed_share_inj':g.apply(lambda d:d.loc[d.DEGREE_INJURY_CD.isin(['02','03','04','05']),'closed'].notna().mean()),
 'late_gt90d':g.apply(lambda d:(d.lag>90).mean()),'lag_p95':g.lag.quantile(.95),'deg_q':g.apply(lambda d:(d.DEGREE_INJURY_CD=='?').sum())})
print(t.to_string())
