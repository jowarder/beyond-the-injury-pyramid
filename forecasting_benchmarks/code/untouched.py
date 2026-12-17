"""Single-shot untouched validation (Rafiul's decision, 16 Dec 2026).
  freeze : fit every model on origins <= 2024Q3 (outcome windows closed by the 2025Q3 origin), score the 2025Q3
           origins (outcomes 2026Q1-2026Q3, never analysed before), write predictions + SHA-256 spec. No outcome is read.
  score  : refuses to run unless the spec exists and the predictions hash matches; then reads the sealed outcomes once.
"""
import sys, json, hashlib, time, numpy as np, pandas as pd, pyarrow.parquet as pq
sys.path.insert(0,'/tmp/w/code'); from evalcore import *
W='/tmp/w/'; E=W+'ext/'; R='/mnt/user-data/uploads/08Dec2026_research_paper/'; OUT='/mnt/project-files/revision_v5/critical_fixes/untouched/'
sha=lambda f: hashlib.sha256(open(f,'rb').read()).hexdigest()
PRIMARY=['LightGBM B','Logistic, 6 count terms','Hours worked']
def load(ver):
    b=pd.read_parquet(E+'base.parquet'); B=pd.read_parquet(E+f'B_{ver}.parquet')
    for c in B.columns:
        if c.startswith('B_cat'): B[c]=B[c].astype(str).astype('category')
    names=[c for c in pq.read_schema(R+'data/processed/panel.parquet').names if c.startswith('B_')]
    B=B[[c for c in names if c in B.columns]+[c for c in B.columns if c not in names]]
    df=pd.concat([b,B],axis=1); df['minor']=df.B_deg0304_w8+df.B_deg0506_w8+(df.B_open_inj_w8 if 'B_open_inj_w8' in df else 0)
    return add_exposure(df[df.hours_w8>=10000].reset_index(drop=True)), list(B.columns)
def freeze():
    import os; os.makedirs(OUT,exist_ok=True); spec={'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),
      'origin':'2025Q3','outcome_quarters':'2026Q1-2026Q3','population':'>=10,000 hours in t-7..t',
      'train':'origins 2001Q4-2024Q3 (incl. 2023Q1-Q2 buffer and 2023Q3-2024Q3 later-period origins), same population',
      'primary_feature_version':'strict (point-in-time, end of quarter t)','secondary_feature_version':'orig (2026 snapshot)',
      'primary_comparisons':['AUPRC and AUROC of LightGBM B (strict) with 95% mine-clustered CI','LightGBM B minus Logistic 6 count terms (AUPRC)','LightGBM B minus Hours worked (AUPRC)'],
      'metrics':'AUROC, AUPRC, top-1%/5% precision, recall and lift, calibration slope/intercept, O/E; 1,000 mine-clustered bootstrap draws, seed 20261208',
      'text_models':'not evaluated (no narrative features exist for 2025Q3 origins)','files':{}}
    for ver in ('strict','orig'):
        df,Bc=load(ver); tr=(df.period!='untouched').to_numpy(); te=~tr
        assert (df.Y[te]==-1).all()
        cfg=json.load(open(W+f'cfg_full_{ver}.json')); Dtr,Dte=df[tr].reset_index(drop=True),df[te].reset_index(drop=True); ytr=Dtr.Y.to_numpy()
        ecats=['B_cat_COAL_METAL_IND','B_cat_CURRENT_MINE_TYPE','B_cat_PRIMARY_CANVASS','B_cat_STATE'] if ver=='orig' else ['B_cat_COAL_METAL_IND','B_cat_STATE']
        S={'Random':np.random.default_rng(SEED).random(len(Dte)),'Hours worked':Dte.lh.to_numpy(),'Minor-injury count':Dte.minor.to_numpy(float)}
        Dtr2=Dtr.copy(); S['Exposure-adjusted excess']=excess_score(Dtr2,Dte.assign(year=2024),ecats)[0]
        S['Prior serious injuries']=Dte.B_serious_w8.to_numpy(float)
        simple=lambda D: pd.DataFrame({'lh':D.lh,'le':D['le'],'lm':np.log1p(D.minor),'ls':np.log1p(D.B_serious_w8),'l0':np.log1p(D.B_deg00_w8),'coal':(D.B_cat_COAL_METAL_IND.astype(str)=='C').astype(float)})
        S['Logistic, 6 count terms']=logit_fit_predict(simple(Dtr),ytr,simple(Dte),C=1e4)
        S['Logistic, full B']=logit_fit_predict(Dtr[Bc],ytr,Dte[Bc])
        S['LightGBM B']=lgb_fit_predict(Dtr[Bc],ytr,Dte[Bc],cfg)
        P=pd.DataFrame(S); P.insert(0,'MINE_ID',Dte.MINE_ID.astype(str).to_numpy()); P.insert(1,'q',Dte.q.to_numpy())
        f=OUT+f'predictions_{ver}.csv'; P.to_csv(f,index=False); spec['files'][f'predictions_{ver}.csv']=sha(f)
        spec[f'config_{ver}']=cfg; spec[f'n_train_{ver}']=int(len(Dtr)); spec[f'n_score_{ver}']=int(len(Dte))
    for f in ('untouched.py','evalcore.py','build_pit.py'): spec['files'][f]=sha(W+'code/'+f)
    json.dump(spec,open(OUT+'FROZEN_SPEC.json','w'),indent=1); print('frozen', sha(OUT+'FROZEN_SPEC.json'))
def score():
    spec=json.load(open(OUT+'FROZEN_SPEC.json'))
    for f,h in spec['files'].items():
        p=OUT+f if f.startswith('predictions') else W+'code/'+f; assert sha(p)==h, f'hash mismatch {f}'
    Y=pd.read_parquet(W+'sealed/untouched_outcomes.parquet'); Y['MINE_ID']=Y.MINE_ID.astype(str)
    res={'spec_sha256':sha(OUT+'FROZEN_SPEC.json'),'scored_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    for ver in ('strict','orig'):
        P=pd.read_csv(OUT+f'predictions_{ver}.csv',dtype={'MINE_ID':str}).merge(Y,on=['MINE_ID','q'],how='left'); assert P.Y.notna().all()
        y=P.Y.to_numpy(); S={k:P[k].to_numpy() for k in P.columns if k not in ('MINE_ID','q','Y','Y_fatal')}
        r={'n':int(len(y)),'events':int(y.sum()),'prevalence':float(y.mean()),'mines':int(P.MINE_ID.nunique()),
           'point':{k:point(y,s) for k,s in S.items()},'calibration':{k:calib(y,s) for k,s in S.items() if k.startswith(('Logistic','LightGBM'))}}
        r['ci95'],r['diff_vs_LightGBM_B']=boot(y,S,P.MINE_ID.to_numpy(),'LightGBM B',n=1000); res[ver]=r
        print(ver, r['n'], r['events'], {k:round(v['auprc'],4) for k,v in r['point'].items()})
    json.dump(res,open(OUT+'untouched_results.json','w'),indent=1)
if __name__=='__main__': {'freeze':freeze,'score':score}[sys.argv[1]]()
