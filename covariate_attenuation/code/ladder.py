"""Yorio-style stepwise covariate-attenuation ladder (minor injuries and no-injury accidents -> serious injury).
Uses the point-in-time panel (work/base.parquet + B_<ver>.parquet), Study 2-4 population/splits."""
import sys, json, hashlib, itertools, numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
W='/mnt/project-files/revision_v5/critical_fixes/work/'
ver=sys.argv[1]; mode=sys.argv[2] if len(sys.argv)>2 else "ladder"
base=pd.read_parquet(W+'base.parquet'); NEED=['B_log_hours_w8','B_employees_w8','B_deg0304_w8','B_deg0506_w8','B_deg00_w8','B_serious_w8','B_cat_STATE','B_cat_COAL_METAL_IND']+(['B_cat_CURRENT_MINE_TYPE','B_cat_PRIMARY_CANVASS'] if ver=='orig' else [])
B=pd.read_parquet(W+f'B_{ver}.parquet',columns=NEED)
p=pd.concat([base,B],axis=1); p=p[p.period.isin(["train","holdout"])]
p["hours8"]=np.expm1(p.B_log_hours_w8); p=p[p.hours8>=10_000].reset_index(drop=True)
p["lh"]=np.log(p.hours8); p["le"]=np.log1p(p.B_employees_w8); p["lh2"]=p.lh**2; p["le2"]=p["le"]**2
p["minor"]=p.B_deg0304_w8+p.B_deg0506_w8; p["prior_serious"]=(p.B_serious_w8>0).astype(float)
p["conf"]=[int(hashlib.sha256(("study2"+str(m)).encode()).hexdigest(),16)%2==1 for m in p.MINE_ID]
disc=p[(~p.conf)&(p.period=="train")]
for k,col in (("MI","minor"),("NI","B_deg00_w8")):
    d=np.log1p(disc[col]); p[k]=(np.log1p(p[col])-d.mean())/d.std()
STRUCT=["B_cat_COAL_METAL_IND"]+(["B_cat_CURRENT_MINE_TYPE","B_cat_PRIMARY_CANVASS"] if ver=="orig" else [])
GROUPS={"size":["le","le2"],"commodity":STRUCT,"exposure":["lh","lh2"],"time":["year"],"state":["B_cat_STATE"],"prior":["prior_serious"]}
CAT={"year"}|set(STRUCT)|{"B_cat_STATE"}
ORDER=["size","commodity","exposure","time","state","prior"]
def design(d,ind,groups):
    cols=[d[[ind]].astype(float)]
    for g in groups:
        for c in GROUPS[g]:
            if c in CAT: cols.append(pd.get_dummies(d[c].astype(str),prefix=c,drop_first=True,dtype=float))
            else: cols.append(d[[c]].astype(float))
    X=sm.add_constant(pd.concat(cols,axis=1),has_constant="add").astype("float64")
    y=d["Y"].to_numpy(float)
    dum=[c for c in X.columns if c.startswith(tuple(CAT))]
    X=X.drop(columns=[c for c in dum if y[X[c].to_numpy()==1].sum()==0 or X[c].sum()==0])
    # mirror Study 4 no-exposure handling: coal dummy collinear with mine type/canvass when those are present without... keep, check rank later
    return X,y
def fit(d,ind,groups,cluster=True):
    X,y=design(d,ind,groups)
    Xa=X.to_numpy(np.float64); N,K=Xa.shape; beta=np.zeros(K); beta[0]=np.log(y.mean()/(1-y.mean()))
    ll=lambda bb: float(np.sum(y*(Xa@bb)-np.logaddexp(0,Xa@bb)))
    cur=ll(beta)
    for it in range(200):
        mu=1/(1+np.exp(-(Xa@beta))); w=mu*(1-mu)
        H=(Xa*w[:,None]).T@Xa; step=np.linalg.lstsq(H,Xa.T@(y-mu),rcond=None)[0]
        t=1.0
        while ll(beta+t*step)<cur-1e-10 and t>1e-6: t/=2
        beta=beta+t*step; new=ll(beta)
        if abs(new-cur)<1e-10*(1+abs(cur)) and np.max(np.abs(t*step))<1e-7: break
        cur=new
    mu=1/(1+np.exp(-(Xa@beta))); jx=list(X.columns).index(ind); b=float(beta[jx])
    if not cluster: return b
    bread=np.linalg.pinv((Xa*(mu*(1-mu))[:,None]).T@Xa)
    g=pd.factorize(d.MINE_ID)[0]; G=g.max()+1
    S=np.zeros((G,K)); np.add.at(S,g,Xa*(y-mu)[:,None])
    V=bread@(S.T@S)@bread*(G/(G-1))*((N-1)/(N-K)); se=float(np.sqrt(V[jx,jx]))
    from scipy.stats import norm
    return {"or":float(np.exp(b)),"lo":float(np.exp(b-1.96*se)),"hi":float(np.exp(b+1.96*se)),"beta":b,"se":se,"p":float(2*norm.sf(abs(b)/se)),"k":int(K),"iters":it}
sets={"discovery":p[(~p.conf)&(p.period=="train")],"confirmation":p[p.conf&(p.period=="train")],"later":p[p.period=="holdout"]}
out={"version":ver,"n":{k:[int(len(v)),int(v.MINE_ID.nunique()),int(v.Y.sum())] for k,v in sets.items()}}
if mode=="ladder":
    for s,d in sets.items():
        d=d.reset_index(drop=True)
        for ind in ("MI","NI"):
            rows=[]; 
            for i in range(len(ORDER)+1):
                r=fit(d,ind,ORDER[:i]); r["step"]="raw" if i==0 else "+"+ORDER[i-1]; rows.append(r); print(ver,s,ind,r["step"],round(r["or"],3),flush=True)
            # Table 1 reconciliation: full model without exposure (size+exposure) terms
            r=fit(d,ind,[g for g in ORDER if g not in ("size","exposure")]); r["step"]="all but size/exposure"; rows.append(r)
            r=fit(d,ind,["exposure"]); r["step"]="hours only (Yorio control)"; rows.append(r)
            out[f"{s}_{ind}"]=rows
    # Yorio-like window: 2006-2017 origins, all mines in train, fatal outcome and serious outcome, hours-only control
    d=p[(p.period=="train")&p.year.between(2006,2017)].reset_index(drop=True)
    yl={}
    for y in ("Y","Y_fatal"):
        dd=d.assign(Y=d[y])
        for ind in ("MI","NI"):
            yl[f"{y}_{ind}"]=[fit(dd,ind,[])|{"step":"raw"},fit(dd,ind,["exposure"])|{"step":"hours only"},fit(dd,ind,ORDER)|{"step":"full"}]
    out["yorio_window"]=yl; out["yorio_window_n"]=[int(len(d)),int(d.MINE_ID.nunique()),int(d.Y.sum()),int(d.Y_fatal.sum())]
else:  # Shapley decomposition of the drop in log OR, confirmation mines
    d=sets[mode].reset_index(drop=True); G=ORDER
    for ind in ("MI","NI"):
        v={}
        for r in range(len(G)+1):
            for S in itertools.combinations(G,r): v[frozenset(S)]=fit(d,ind,list(S),cluster=False)
        n=len(G); from math import factorial
        sh={g:sum(factorial(len(S))*factorial(n-len(S)-1)/factorial(n)*(v[S]-v[S|{g}]) for S in v if g not in S) for g in G}
        out[f"shapley_{ind}"]={"raw":v[frozenset()],"full":v[frozenset(G)],"drop_by_group":sh,
          "alone":{g:v[frozenset()]-v[frozenset([g])] for g in G},"last":{g:v[frozenset(G)-{g}]-v[frozenset(G)] for g in G}}
        print(ind,json.dumps(out[f"shapley_{ind}"],indent=1),flush=True)
json.dump(out,open(f"/home/user/yorio/res_{ver}_{mode}.json","w"),indent=1)
