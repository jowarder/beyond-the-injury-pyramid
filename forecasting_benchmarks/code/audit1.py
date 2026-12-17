import pandas as pd, numpy as np
U='/mnt/user-data/uploads/08Dec2026_research_paper/data/raw/'; P='/mnt/project-files/'
cl=lambda s: s.astype('string').str.strip().str.strip('"').str.strip()
acc=pd.concat([pd.read_parquet(U+'accidents.parquet'),pd.read_parquet(P+'accidents_holdout.parquet')],ignore_index=True)
for c in acc.columns: acc[c]=cl(acc[c])
acc['date']=pd.to_datetime(acc.ACCIDENT_DT,format='%m/%d/%Y',errors='coerce')
acc['yr']=acc.date.dt.year
print(acc[['DOCUMENT_NO','ACCIDENT_DT','CLOSED_DOC_NO','RETURN_TO_WORK_DT','INVEST_BEGIN_DT','DEGREE_INJURY_CD','DAYS_LOST','SCHEDULE_CHARGE']].sample(15,random_state=1).to_string())
print(acc.DOCUMENT_NO.str.len().value_counts().head())
acc['dprefix']=acc.DOCUMENT_NO.str[:4]
print(pd.crosstab(acc.yr, acc.DOCUMENT_NO.str[:3]).iloc[-30:, :].loc[:, lambda d: d.sum()>500].to_string())
acc.to_parquet('acc_all.parquet')
