import pandas as pd, numpy as np
U='/mnt/user-data/uploads/08Dec2026_research_paper/data/raw/'; P='/mnt/project-files/'
cols=['VIOLATION_NO','EVENT_NO','MINE_ID','VIOLATION_ISSUE_DT','SIG_SUB','NEGLIGENCE','LIKELIHOOD','CIT_ORD_SAFE','SECTION_OF_ACT','SECTION_OF_ACT_1','SECTION_OF_ACT_2','TERMINATION_TYPE','TERMINATION_DT','VACATE_DT','PROPOSED_PENALTY','AMOUNT_DUE','BILL_PRINT_DT','FINAL_ORDER_ISSUE_DT','LAST_ACTION_CD','LAST_ACTION_DT','CONTESTED_IND','CONTESTED_DT','ASMT_GENERATED_IND','SPECIAL_ASSESS','PART_SECTION','REPLACED_BY_ORDER_NO']
v=pd.concat([pd.read_parquet(U+'violations.parquet',columns=cols),pd.read_parquet(P+'violations_holdout.parquet',columns=cols)],ignore_index=True)
for c in cols: v[c]=v[c].astype('string').str.strip().str.strip('"').str.strip()
D=lambda c: pd.to_datetime(v[c],format='%m/%d/%Y',errors='coerce')
v['iss']=D('VIOLATION_ISSUE_DT');
for c in ['BILL_PRINT_DT','FINAL_ORDER_ISSUE_DT','LAST_ACTION_DT','CONTESTED_DT','TERMINATION_DT','VACATE_DT']: v[c+'_d']=D(c)
v['qend']=v.iss.dt.to_period('Q').dt.end_time.dt.normalize()
print('n',len(v),'issue date ok',v.iss.notna().mean())
for c in ['TERMINATION_TYPE','LAST_ACTION_CD','CONTESTED_IND','ASMT_GENERATED_IND','SPECIAL_ASSESS','SIG_SUB','NEGLIGENCE','CIT_ORD_SAFE']:
    print(c, v[c].value_counts(dropna=False).head(12).to_dict())
for c in ['BILL_PRINT_DT','FINAL_ORDER_ISSUE_DT','LAST_ACTION_DT','CONTESTED_DT']:
    lag=(v[c+'_d']-v.iss).dt.days
    print(c,'present',round(v[c+'_d'].notna().mean(),3),'lag pct',lag.quantile([.1,.5,.9,.99]).round().tolist(),'after qend',round((v[c+'_d']>v.qend).mean(),3),'after qend+1q',round((v[c+'_d']>v.qend+pd.offsets.QuarterEnd(1)).mean(),3))
pp=pd.to_numeric(v.PROPOSED_PENALTY,errors='coerce')
print('penalty>0',(pp>0).mean(),' penalty>0 & bill after qend', ((pp>0)&(v.BILL_PRINT_DT_d>v.qend)).mean()/(pp>0).mean())
print('contested share by issue year'); print(v.assign(y=v.iss.dt.year).groupby('y').agg(contested=('CONTESTED_IND',lambda x:(x=='Y').mean()),ss=('SIG_SUB',lambda x:(x=='Y').mean()), pen_missing=('PROPOSED_PENALTY',lambda x:pd.to_numeric(x,errors='coerce').isna().mean()),n=('MINE_ID','size')).tail(26).round(3).to_string())
print('vacated', (v.VACATE_DT_d.notna()).mean())
v.to_parquet('vio_all.parquet')
