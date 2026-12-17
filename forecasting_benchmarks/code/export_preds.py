import pandas as pd, numpy as np, sys, os
O='/mnt/project-files/revision_v5/critical_fixes/'; os.makedirs(O,exist_ok=True)
for ver in sys.argv[1:]:
    P=pd.read_pickle(f'/tmp/w/preds_{ver}.pkl'); parts=[]
    for pop,S in P.items():
        d=S['keys'].copy(); d['Y']=S['y']; d.insert(2,'population',pop)
        for k,v in S.items():
            if k not in ('keys','y'): d[k]=v
        parts.append(d)
    df=pd.concat(parts,ignore_index=True); df.to_parquet(O+f'predictions_holdout_{ver}.parquet',index=False); print(ver,df.shape)
