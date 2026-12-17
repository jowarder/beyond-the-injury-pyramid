"""Seed sensitivity: refit LightGBM with 10 seeds (orig and strict) to show the run-to-run noise floor of AUPRC."""
import sys, json, numpy as np, pandas as pd
sys.argv=['x','orig','0']; CODE=open('/tmp/w/code/run_eval.py').read().split("out={'version'")[0]
res={}
VERS=sys.argv_vers if hasattr(sys,'argv_vers') else ['strict']
for ver in VERS:
    sys.argv=['x',ver,'0']; exec(CODE)
    cfg=json.load(open(W+f'cfg_full_{ver}.json'))
    r={}
    for pn,pm in (('FULL',df.hours_w8>=10000),('NARR',df.narr==1)):
        pm=pm.to_numpy(); tr=pm&(df.period=='train').to_numpy(); te=pm&(df.period=='holdout').to_numpy(); y=df.Y[te].to_numpy()
        sets={'LightGBM B':(Bcols,cfg if pn=='FULL' else frozen['B'])}
        if pn=='NARR': sets['LightGBM B+T']=(Bcols+Tcols,frozen['B+T'])
        for k,(cols,c) in sets.items():
            r[f'{pn}|{k}']=[float(ap(y,lgb_fit_predict(df.loc[tr,cols],df.Y[tr],df.loc[te,cols],c,seed=SEED+s))) for s in range(10)]
            print(ver,pn,k,np.round(r[f'{pn}|{k}'],4),flush=True)
        if pn=='NARR': r['NARR|delta_BT_minus_B']=list(np.array(r['NARR|LightGBM B+T'])-np.array(r['NARR|LightGBM B']))
    res[ver]=r
json.dump(res,open('/tmp/w/seeds_strict.json','w'),indent=1)
