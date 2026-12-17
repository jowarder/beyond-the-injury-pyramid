import pandas as pd, numpy as np
acc=pd.read_parquet('acc_all.parquet')
def dec(s, pre):
    s=s.fillna(""); ok=(s.str.len().eq(12)&s.str[:2].eq(pre)).fillna(False).astype(bool)
    y=pd.to_numeric(s.str[2:5],errors='coerce')+2000; d=pd.to_numeric(s.str[5:8],errors='coerce')
    out=pd.to_datetime(y.astype('Int64').astype(str)+'-01-01',errors='coerce')+pd.to_timedelta(d-1,unit='D')
    return out.where(ok & d.between(1,366))
print('doc prefixes', acc.DOCUMENT_NO.str[:2].value_counts().head(), acc.CLOSED_DOC_NO.str[:2].value_counts().head())
acc['recv']=dec(acc.DOCUMENT_NO,'22'); acc['closed']=dec(acc.CLOSED_DOC_NO,'32')
acc['lag']=(acc.recv-acc.date).dt.days; acc['clag']=(acc.closed-acc.date).dt.days
print('decode ok', acc.recv.notna().mean(), 'closed present', acc.closed.notna().mean())
print(acc.lag.describe(percentiles=[.01,.05,.5,.9,.95,.99,.999]))
print('negative lag share', (acc.lag<0).mean())
acc['deg']=acc.DEGREE_INJURY_CD
print(acc.groupby('deg').agg(n=('lag','size'),lag_med=('lag','median'),lag_p95=('lag',lambda x:x.quantile(.95)),closed=('closed',lambda x:x.notna().mean()),clag_med=('clag','median'),clag_p90=('clag',lambda x:x.quantile(.9))).to_string())
acc.to_parquet('acc_all.parquet')
