import sys, json, time, numpy as np, pandas as pd
sys.path.insert(0,'/tmp/w/code'); from evalcore import *
VER=sys.argv[1]; W='/tmp/w/'; R='/mnt/user-data/uploads/08Dec2026_research_paper/'
NBOOT=int(sys.argv[2]) if len(sys.argv)>2 else 1000
t0=time.time(); log=lambda *a: print(f"[{time.time()-t0:.0f}s]",*a,flush=True)
b=pd.read_parquet(W+'base.parquet'); src='strict' if VER=='immutable' else VER
B=pd.read_parquet(W+f'B_{src}.parquet')
for c in B.columns:
    if c.startswith('B_cat'): B[c]=B[c].astype(str).astype('category')
MOD=['ss','ss_rate','high_neg','log_penalty','s104b','s104d']
if VER=='immutable': B=B.drop(columns=[f'B_{m}_w{w}' for m in MOD for w in (8,4)])
# use the paper's exact panel values wherever a column is unchanged (float round-off in a few rows otherwise perturbs LightGBM bins)
import pyarrow.parquet as pq
PB=pd.read_parquet(R+'data/processed/panel.parquet',columns=[c for c in pq.read_schema(R+'data/processed/panel.parquet').names if c.startswith('B_')])
BO=pd.read_parquet(W+'B_orig.parquet')
for c in B.columns:
    if c not in PB: continue
    if c.startswith('B_cat'):
        if VER=='orig': B[c]=PB[c]
        continue
    if np.allclose(B[c].to_numpy(float),BO[c].to_numpy(float),rtol=1e-9,atol=1e-12,equal_nan=True): B[c]=PB[c].to_numpy()
order=[c for c in PB.columns if c in B.columns]+[c for c in B.columns if c not in PB.columns]
B=B[order]
del PB,BO
Bcols=list(B.columns)
panel=pd.read_parquet(R+'data/processed/panel.parquet',columns=['eligible_primary'])
df=pd.concat([b,B],axis=1); del B; df['narr']=panel.eligible_primary.to_numpy()
df['minor']=df.B_deg0304_w8+df.B_deg0506_w8+(df.B_open_inj_w8 if 'B_open_inj_w8' in df else 0)
df=add_exposure(df)
ecats=['B_cat_COAL_METAL_IND','B_cat_CURRENT_MINE_TYPE','B_cat_PRIMARY_CANVASS','B_cat_STATE'] if VER=='orig' else ['B_cat_COAL_METAL_IND','B_cat_STATE']
# text blocks (cached features from the paper, merged on MINE_ID,q)
d='data/processed/'
T=pd.read_parquet(R+d+'text_R.parquet').merge(pd.read_parquet(R+d+'text_E_minilm.parquet'),on=['MINE_ID','q'],how='outer')
key=pd.DataFrame({'MINE_ID':df.MINE_ID.astype(str),'q':df.q}); T['MINE_ID']=T.MINE_ID.astype(str)
T=key.merge(T,on=['MINE_ID','q'],how='left')
R_lvl=[c for c in T.columns if c.startswith('R') and c.endswith('_level') and not c.startswith(('R2a','R2b','R2c'))]
Tcols=R_lvl+[c.replace('_level','_drift') for c in R_lvl]+['E2_disp_level','E3_peer_level','E1_excess_drift','E2_disp_drift','E3_peer_drift','drift_missing','drift_missing_E']
for c in Tcols: df[c]=T[c].to_numpy()
del T,key
import gc; gc.collect()
frozen=json.load(open(R+'results/holdout_results.json'))['configs']
out={'version':VER,'n_B':len(Bcols)}
df=df[(df.hours_w8>0)].reset_index(drop=True)
pops={'FULL':df.hours_w8>=10000,'ALL':df.hours_w8>0,'NARR':df.narr==1}
# --- LightGBM configuration for the full population
cfgf=W+f'cfg_full_{src}.json'
try: cfg=json.load(open(cfgf))
except FileNotFoundError:
    trn=df[pops['FULL'].to_numpy()&(df.period=='train').to_numpy()].reset_index(drop=True)
    cfg,S=tune(trn,Bcols); json.dump(cfg,open(cfgf,'w')); log('tuned',cfg)
out['cfg_full']=cfg
preds={}
for pn,pm in pops.items():
    pm=pm.to_numpy(); tr=pm&(df.period=='train').to_numpy(); te=pm&(df.period=='holdout').to_numpy()
    Dtr,Dte=df[tr].reset_index(drop=True),df[te].reset_index(drop=True); y=Dte.Y.to_numpy(); ytr=Dtr.Y.to_numpy()
    S={}
    S['Random']=np.random.default_rng(SEED).random(len(y))
    S['Hours worked']=Dte.lh.to_numpy()
    S['Minor-injury count']=Dte.minor.to_numpy(float)
    log(pn,'start excess'); ex,pr2=excess_score(Dtr if pn!='ALL' else Dtr[Dtr.hours_w8>=10000],Dte,ecats); S['Exposure-adjusted excess']=ex; out.setdefault('excess_pseudo_r2',{})[pn]=pr2
    S['Prior serious injuries']=Dte.B_serious_w8.to_numpy(float)
    simple=lambda D: pd.DataFrame({'lh':D.lh,'le':D['le'],'lm':np.log1p(D.minor),'ls':np.log1p(D.B_serious_w8),'l0':np.log1p(D.B_deg00_w8),'coal':(D.B_cat_COAL_METAL_IND.astype(str)=='C').astype(float)})
    log(pn,'excess done'); S['Logistic, 6 count terms']=logit_fit_predict(simple(Dtr),ytr,simple(Dte),C=1e4)
    S['Logistic, full B']=logit_fit_predict(Dtr[Bcols],ytr,Dte[Bcols]); log(pn,'logit done')
    c=cfg if pn!='NARR' else frozen['B']
    S['LightGBM B']=lgb_fit_predict(Dtr[Bcols],ytr,Dte[Bcols],c); log(pn,'lgb done')
    if pn=='NARR':
        S['LightGBM B+T']=lgb_fit_predict(Dtr[Bcols+Tcols],ytr,Dte[Bcols+Tcols],frozen['B+T'])
        # full-population model, scored on the narrative subset (same rows)
        fm=preds['FULL']; idx=pd.Series(np.arange(len(fm['keys'])),index=pd.MultiIndex.from_frame(fm['keys']))
        k=idx.reindex(pd.MultiIndex.from_frame(Dte[['MINE_ID','q']].astype({'MINE_ID':str}))).to_numpy()
        ok=~np.isnan(k); out['narr_rows_in_full']=int(ok.sum())
        S['LightGBM B (full-pop model)']=np.where(ok,fm['LightGBM B'][np.nan_to_num(k).astype(int)],np.nan)
        fullpop=S.pop('LightGBM B (full-pop model)')
        ov={k2:S[k2][ok] for k2 in ('LightGBM B','LightGBM B+T')}; ov['LightGBM B (full-pop model)']=fullpop[ok]
        yo=y[ok]; ci_o,dif_o=boot(yo,ov,Dte.MINE_ID.to_numpy()[ok],'LightGBM B',n=NBOOT)
        out['NARR_overlap']={'n':int(ok.sum()),'events':int(yo.sum()),'point':{k2:point(yo,v) for k2,v in ov.items()},'ci95':ci_o,'diff_vs_LightGBM_B':dif_o}
    res={'n':int(len(y)),'events':int(y.sum()),'prevalence':float(y.mean()),'mines':int(Dte.MINE_ID.nunique()),'n_train':int(len(Dtr)),'events_train':int(ytr.sum())}
    res['point']={k:point(y,s) for k,s in S.items()}
    res['calibration']={k:calib(y,s) for k,s in S.items() if k.startswith(('Logistic','LightGBM'))}
    dec=lambda s: pd.DataFrame({'p':s,'y':y}).assign(d=lambda z: pd.qcut(z.p.rank(method='first'),10,labels=False)).groupby('d').agg(pred=('p','mean'),obs=('y','mean'),n=('y','size')).to_dict('list')
    res['calibration_deciles']={k:dec(s) for k,s in S.items() if k.startswith(('Logistic','LightGBM'))}
    ci,dif=boot(y,S,Dte.MINE_ID.to_numpy(),'LightGBM B',n=NBOOT); res['ci95']=ci; res['diff_vs_LightGBM_B']=dif
    out[pn]=res; log(pn,'boot done', {k:round(v['auprc'],4) for k,v in res['point'].items()})
    preds[pn]={**S,'keys':Dte[['MINE_ID','q']].astype({'MINE_ID':str}),'y':y}
json.dump(out,open(W+f'res_{VER}.json','w'),indent=1)
pd.to_pickle(preds,W+f'preds_{VER}.pkl'); log('done')
