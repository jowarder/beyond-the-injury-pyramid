import numpy as np, pandas as pd, lightgbm as lgb, statsmodels.api as sm, warnings
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
warnings.filterwarnings("ignore")
SEED=20261208
def search_space(n=12, seed=SEED):   # identical to code/10_analysis.py
    r=np.random.default_rng(seed)
    return [dict(learning_rate=float(10**r.uniform(-2.0,-1)),num_leaves=int(r.integers(8,96)),
                 min_child_samples=int(r.integers(50,400)),feature_fraction=float(r.uniform(0.4,1.0)),
                 bagging_fraction=float(r.uniform(0.6,1.0)),bagging_freq=1,lambda_l2=float(10**r.uniform(-2,2)),
                 max_depth=int(r.choice([-1,4,6])),n_estimators=int(r.integers(150,500))) for _ in range(n)]
def lgb_fit_predict(Xtr,ytr,Xte,params,seed=SEED):
    p=dict(objective="binary",verbose=-1,seed=seed,deterministic=True,n_jobs=4,**params); n=p.pop("n_estimators")
    return lgb.train(p,lgb.Dataset(Xtr,ytr),num_boost_round=n).predict(Xte)
def logit_fit_predict(Xtr,ytr,Xte,C=0.1):  # identical to code/10_analysis.py
    cats=[c for c in Xtr.columns if str(Xtr[c].dtype)=="category"]; nums=[c for c in Xtr.columns if c not in cats]
    pre=ColumnTransformer([("n",StandardScaler(),nums),("c",OneHotEncoder(handle_unknown="ignore",min_frequency=50),cats)])
    m=make_pipeline(pre,LogisticRegression(C=C,max_iter=2000)); Xtr,Xte=Xtr.copy(),Xte.copy()
    Xtr[nums],Xte[nums]=Xtr[nums].fillna(0),Xte[nums].fillna(0)
    for c in cats: Xtr[c],Xte[c]=Xtr[c].astype(str),Xte[c].astype(str)
    m.fit(Xtr,ytr); return m.predict_proba(Xte)[:,1]
def tune(df,cols,years=range(2016,2022),configs=None):
    configs=configs or search_space(); y=df.Y.to_numpy(); S=np.zeros((len(configs),len(years)))
    for j,v in enumerate(years):
        tr=(df.q.to_numpy()<=4*v-6); va=(df.year==v).to_numpy()
        for i,c in enumerate(configs): S[i,j]=ap(y[va],lgb_fit_predict(df.loc[tr,cols],y[tr],df.loc[va,cols],c))
    return configs[int(S.mean(1).argmax())], S
# ---------------- expected minor-injury model (Study 2 form) fitted on training rows only
def design(p,cats,year_ref=None):
    X=p[["lh","le","lh2","le2"]].astype(float)
    yr=p.year.clip(upper=2022) if year_ref is None else p.year.clip(upper=year_ref)
    d=[pd.get_dummies(p[c].astype(str),prefix=c,drop_first=True,dtype=float) for c in cats]+[pd.get_dummies(yr.astype(str),prefix="yr",drop_first=True,dtype=float)]
    return sm.add_constant(pd.concat([X,*d],axis=1),has_constant="add")
def add_exposure(p):
    p=p.copy(); h=p.hours_w8.clip(lower=1); p["lh"]=np.log(h); p["le"]=np.log1p(p.B_employees_w8); p["lh2"]=p["lh"]**2; p["le2"]=p["le"]**2; return p
def excess_score(trn,tst,cats):
    from sklearn.linear_model import PoissonRegressor
    X=design(trn,cats).drop(columns="const").astype("float32"); mu=X.mean(); sd=X.std().replace(0,1)
    y=trn.minor.to_numpy(float)
    m=PoissonRegressor(alpha=1e-6,max_iter=3000,tol=1e-7).fit(((X-mu)/sd).to_numpy(),y)
    Xt=design(tst,cats).drop(columns="const").reindex(columns=X.columns,fill_value=0.0).astype("float32")
    E=m.predict(((Xt-mu)/sd).to_numpy())
    Ef=m.predict(((X-mu)/sd).to_numpy()); dev=lambda mu_: 2*np.sum(np.where(y>0,y*np.log(np.where(y>0,y,1)/mu_),0)-(y-mu_))
    return np.log((tst.minor.to_numpy()+0.5)/(np.asarray(E)+0.5)), float(1-dev(Ef)/dev(np.full_like(y,y.mean())))
# ---------------- metrics
def prec_at(y,s,frac):
    """expected precision/recall in the top `frac` with random tie-breaking at the cut"""
    n=len(y); k=max(1,int(round(frac*n))); o=np.argsort(-s,kind="stable"); ss=s[o]; thr=ss[k-1]
    above=s>thr; tie=s==thr; na=above.sum(); need=k-na
    hits=y[above].sum()+ (y[tie].mean()*need if need>0 else 0)
    return hits/k, hits/max(y.sum(),1)
def calib(y,p):
    p=np.clip(p,1e-6,1-1e-6); lp=np.log(p/(1-p))
    try:
        m=sm.GLM(y,sm.add_constant(lp),family=sm.families.Binomial()).fit(); slope=float(m.params[1])
        m0=sm.GLM(y,np.ones((len(y),1)),family=sm.families.Binomial(),offset=lp).fit(); citl=float(m0.params[0])
    except Exception: slope=citl=np.nan
    return {"brier":float(np.mean((p-y)**2)),"mean_pred":float(p.mean()),"obs":float(y.mean()),"O_E":float(y.mean()/p.mean()),"cal_slope":slope,"cal_intercept":citl}
def point(y,s):
    p1,r1=prec_at(y,s,.01); p5,r5=prec_at(y,s,.05); prev=y.mean()
    return {"auroc":float(auc(y,s)),"auprc":float(ap(y,s)),"prec_top1":p1,"recall_top1":r1,"lift_top1":p1/prev,
            "prec_top5":p5,"recall_top5":r5,"lift_top5":p5/prev}
def boot(y,scores,mines,ref,n=1000,seed=SEED):
    """mine-clustered bootstrap: CIs for every metric of every model, and paired differences vs `ref`"""
    r=np.random.default_rng(seed); um,inv=np.unique(mines,return_inverse=True)
    order=np.argsort(inv,kind="stable"); starts=np.r_[0,np.cumsum(np.bincount(inv))]
    groups=[order[starts[k]:starts[k+1]] for k in range(len(um))]
    res={k:[] for k in scores}; dif={k:[] for k in scores if k!=ref}
    for _ in range(n):
        idx=np.concatenate([groups[g] for g in r.integers(0,len(um),len(um))]); yy=y[idx]
        if yy.sum()==0: continue
        pt={k:point(yy,s[idx]) for k,s in scores.items()}
        for k in scores: res[k].append(pt[k])
        for k in dif: dif[k].append({m:pt[k][m]-pt[ref][m] for m in ("auroc","auprc","lift_top1","lift_top5")})
    ci=lambda L,m:[float(np.quantile([d[m] for d in L],.025)),float(np.quantile([d[m] for d in L],.975))]
    out={k:{m:ci(v,m) for m in v[0]} for k,v in res.items()}
    dout={k:{m:{"ci95":ci(v,m),"p_le0":float(np.mean([d[m]<=0 for d in v]))} for m in v[0]} for k,v in dif.items()}
    return out,dout
