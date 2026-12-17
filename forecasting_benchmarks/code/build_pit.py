"""Point-in-time rebuild of the structured baseline B (reviewer Issue 3).

Builds three versions of the 67-feature block on the same mine-quarter origins as panel.parquet:
  orig   : as in code/02_build_panel.py (2026 snapshot values) -- must reproduce panel.parquet exactly
  strict : only information received by the END OF QUARTER t (the origin)
  buffer : only information received by the end of quarter t+1 (the skipped reporting quarter)
Point-in-time rules (see LEAKAGE_AUDIT.md):
  * Accident records enter on their receipt date, decoded from DOCUMENT_NO (22 YYY DDD NNNN).
  * Severity sub-class (02-06,10) is used only once the closing document (CLOSED_DOC_NO, 32 YYY DDD NNNN)
    has been received; before that the record counts as an open injury of unknown severity.
    Fatalities (01) and accident-only (00) are known at receipt.
  * Proposed penalties enter on BILL_PRINT_DT (assessment), not the issue date.
  * Static descriptors from the 2026 Mines table are replaced: state from the MINE_ID prefix (fixed at
    ID assignment), coal/metal from the quarterly production file; current mine type and canvass dropped.
"""
import sys, numpy as np, pandas as pd
U='/mnt/user-data/uploads/08Dec2026_research_paper/data/raw/'; P='/mnt/project-files/'
SERIOUS={"01","02"}; NONSERIOUS={"00","03","04","05","06","10"}
DEG_GROUPS={"deg00":{"00"},"deg0304":{"03","04"},"deg0506":{"05","06"},"deg10":{"10"}}
INJ_NF={"03","04","05","06","10"}
qidx=lambda y,q: 4*np.asarray(y,dtype='int64')+np.asarray(q,dtype='int64')-1
def q_of_date(d): return pd.Series(qidx(d.dt.year.fillna(0),d.dt.quarter.fillna(1)),index=d.index).where(d.notna())
Q=lambda s: qidx(int(s[:4]),int(s[-1]))
TRAIN=(Q("2001Q4"),Q("2022Q4")); BUFFER=(Q("2023Q1"),Q("2023Q2")); HOLD=(Q("2023Q3"),Q("2024Q4"))
def clean_id(s):
    s=s.astype("string").str.strip().str.strip('"').str.strip(); return s.str.lstrip("0").replace("",pd.NA)
def clean_code(s,width=2):
    s=s.astype("string").str.strip().str.strip('"').str.strip(); num=pd.to_numeric(s,errors="coerce")
    return num.astype("Int64").astype("string").str.zfill(width).where(num.notna(),s)
def to_date(s,fmt="%m/%d/%Y"):
    s=s.astype("string").str.strip().str.strip('"'); d=pd.to_datetime(s,format=fmt,errors="coerce")
    if d.isna().mean()>0.5: d=pd.to_datetime(s,format="mixed",errors="coerce")
    return d
def docdate(s,pre):
    s=s.astype("string").str.strip().str.strip('"').fillna("")
    ok=(s.str.len().eq(12)&s.str[:2].eq(pre)).fillna(False).astype(bool)
    y=pd.to_numeric(s.str[2:5].where(ok),errors="coerce")+2000; d=pd.to_numeric(s.str[5:8].where(ok),errors="coerce")
    ok=ok&d.between(1,366).fillna(False).astype(bool)
    out=pd.to_datetime(y.where(ok).astype("Int64").astype("string")+"-01-01",errors="coerce")+pd.to_timedelta(d.where(ok)-1,unit="D")
    return out
def read(t, cols=None):
    tr={'accidents':U,'violations':U,'inspections':U,'mines_prod_quarterly':U}.get(t,P)
    df=pd.read_parquet(tr+t+'.parquet',columns=cols)
    try: h=pd.read_parquet(P+t+'_holdout.parquet',columns=cols); df=pd.concat([df,h],ignore_index=True)
    except FileNotFoundError: pass
    return df

class Grid:
    def __init__(s,mines,q0,q1): s.mines=pd.Index(sorted(mines)); s.q0,s.q1=q0,q1; s.nq=q1-q0+1
    def _ij(s,mine,q):
        i=s.mines.get_indexer(mine); j=np.asarray(q,dtype='int64')-s.q0; return i,j
    def array(s,mine,q,w=None):
        a=np.zeros((len(s.mines),s.nq)); i,j=s._ij(mine,q); ok=(i>=0)&(j>=0)&(j<s.nq)
        np.add.at(a,(i[ok],j[ok]),1.0 if w is None else np.asarray(w,dtype='float64')[ok]); return a
    def interval(s,mine,lo,hi,w=None):
        """sum over records of weight * 1[lo <= t <= hi] (per origin t), via a difference array"""
        lo=np.asarray(lo,dtype='int64'); hi=np.asarray(hi,dtype='int64'); i=s.mines.get_indexer(mine)
        wt=np.ones(len(lo)) if w is None else np.asarray(w,dtype='float64')
        lo=np.clip(lo,s.q0,s.q1+1); hi=np.clip(hi,s.q0-1,s.q1)
        ok=(i>=0)&(lo<=hi)
        a=np.zeros((len(s.mines),s.nq+1))
        np.add.at(a,(i[ok],lo[ok]-s.q0),wt[ok]); np.add.at(a,(i[ok],hi[ok]+1-s.q0),-wt[ok])
        return np.cumsum(a,axis=1)[:,:-1]
    @staticmethod
    def trailing(a,w):
        cs=np.cumsum(np.pad(a,((0,0),(1,0))),axis=1); out=cs[:,1:].copy(); out[:,w:]-=cs[:,1:-w]; return out
    @staticmethod
    def leading(a,lo,hi):
        cs=np.cumsum(np.pad(a,((0,0),(1,hi+1))),axis=1); n=a.shape[1]; idx=np.arange(n); return cs[:,idx+hi+1]-cs[:,idx+lo]

BIG=10**6
def build():
    prod=read("mines_prod_quarterly",["MINE_ID","CAL_YR","CAL_QTR","HOURS_WORKED","AVG_EMPLOYEE_CNT","SUBUNIT_CD","COAL_METAL_IND"])
    prod["MINE_ID"]=clean_id(prod["MINE_ID"]); prod["q"]=qidx(pd.to_numeric(prod["CAL_YR"]),pd.to_numeric(prod["CAL_QTR"]))
    prod["HOURS_WORKED"]=pd.to_numeric(prod["HOURS_WORKED"],errors="coerce").fillna(0)
    prod["AVG_EMPLOYEE_CNT"]=pd.to_numeric(prod["AVG_EMPLOYEE_CNT"],errors="coerce").fillna(0)
    prod["SUBUNIT_CD"]=clean_code(prod["SUBUNIT_CD"])
    mq=prod.groupby(["MINE_ID","q"],as_index=False).agg(hours=("HOURS_WORKED","sum"),employees=("AVG_EMPLOYEE_CNT","sum"))
    acc=read("accidents"); acc["MINE_ID"]=clean_id(acc["MINE_ID"]); acc["deg"]=clean_code(acc["DEGREE_INJURY_CD"])
    acc["date"]=to_date(acc["ACCIDENT_DT"]); acc["q"]=q_of_date(acc["date"])
    acc=acc[acc["MINE_ID"].notna()&acc["q"].notna()].copy(); acc["q"]=acc["q"].astype("int64")
    acc["contractor"]=clean_id(acc["CONTRACTOR_ID"]).notna()
    acc["text"]=acc["NARRATIVE"].astype("string").fillna("").str.strip().str.strip('"').str.strip()
    rc=docdate(acc["DOCUMENT_NO"],"22"); cd=docdate(acc["CLOSED_DOC_NO"],"32")
    acc["qa"]=q_of_date(rc).fillna(acc["q"]).astype("int64"); acc["qa"]=np.maximum(acc["qa"],acc["q"])
    acc["qc"]=q_of_date(cd).fillna(-BIG).astype("int64")
    q0=int(min(mq.q.min(),acc.q.min())); q1=int(max(mq.q.max(),acc.q.max()))+5
    G=Grid(set(mq.MINE_ID)|set(acc.MINE_ID),q0,q1)
    serious=acc[acc.deg.isin(SERIOUS)]; sib=set(zip(serious.MINE_ID,serious.date))
    nar=acc[acc.deg.isin(NONSERIOUS)&(acc.text.str.len()>0)].copy()
    nar=nar[[(m,d) not in sib for m,d in zip(nar.MINE_ID,nar.date)]].drop_duplicates(["MINE_ID","date","text"])

    A={}  # snapshot arrays (event-quarter based), used for orig and for outcomes
    A["hours"]=G.array(mq.MINE_ID,mq.q,mq.hours); A["employees"]=G.array(mq.MINE_ID,mq.q,mq.employees)
    A["serious"]=G.array(serious.MINE_ID,serious.q)
    A["fatal"]=G.array(acc.loc[acc.deg=="01","MINE_ID"],acc.loc[acc.deg=="01","q"])
    # ----- inspections / violations / orders / ownership
    ins=read("inspections",["MINE_ID","INSPECTION_BEGIN_DT","SUM(TOTAL_ON_SITE_HOURS)"]); ins["MINE_ID"]=clean_id(ins.MINE_ID)
    ins["q"]=q_of_date(to_date(ins.INSPECTION_BEGIN_DT)); ins=ins[ins.MINE_ID.notna()&ins.q.notna()]
    EV={}  # per-source event-quarter arrays that are not affected by the point-in-time rules
    EV["inspections"]=G.array(ins.MINE_ID,ins.q.astype("int64"))
    EV["insp_hours"]=G.array(ins.MINE_ID,ins.q.astype("int64"),pd.to_numeric(ins["SUM(TOTAL_ON_SITE_HOURS)"],errors="coerce").fillna(0))
    vio=read("violations",["MINE_ID","VIOLATION_ISSUE_DT","SIG_SUB","NEGLIGENCE","CIT_ORD_SAFE","SECTION_OF_ACT","SECTION_OF_ACT_1","SECTION_OF_ACT_2","PROPOSED_PENALTY","BILL_PRINT_DT"])
    vio["MINE_ID"]=clean_id(vio.MINE_ID); vio["q"]=q_of_date(to_date(vio.VIOLATION_ISSUE_DT))
    vio=vio[vio.MINE_ID.notna()&vio.q.notna()].copy(); vio["q"]=vio.q.astype("int64")
    up=lambda c: vio[c].astype("string").str.strip().str.strip('"').str.upper().fillna("")
    EV["violations"]=G.array(vio.MINE_ID,vio.q)
    m=up("SIG_SUB").str.strip().eq("Y"); EV["ss"]=G.array(vio.loc[m,"MINE_ID"],vio.loc[m,"q"])
    m=up("NEGLIGENCE").str.contains("HIGH|RECKLESS",regex=True); EV["high_neg"]=G.array(vio.loc[m,"MINE_ID"],vio.loc[m,"q"])
    m=up("CIT_ORD_SAFE").str.contains("ORDER"); EV["orders"]=G.array(vio.loc[m,"MINE_ID"],vio.loc[m,"q"])
    sec=up("SECTION_OF_ACT")+" "+up("SECTION_OF_ACT_1")+" "+up("SECTION_OF_ACT_2")
    for tag,pat in {"s104b":r"104\s*\(?B\)?","s104d":r"104\s*\(?D"}.items():
        m=sec.str.contains(pat,regex=True); EV[tag]=G.array(vio.loc[m,"MINE_ID"],vio.loc[m,"q"])
    pen=pd.to_numeric(vio.PROPOSED_PENALTY,errors="coerce").fillna(0)
    vio["qb"]=q_of_date(to_date(vio.BILL_PRINT_DT)).fillna(BIG).astype("int64"); vio["qb"]=np.maximum(vio.qb,vio.q)
    o=read("orders_107a"); o.columns=[c.strip() for c in o.columns]; o["MINE_ID"]=clean_id(o["MINE ID"].astype("string").str.replace("\t",""))
    o["q"]=q_of_date(to_date(o["VIOLATION DATE ISSUED"])); o=o[o.MINE_ID.notna()&o.q.notna()]
    EV["o107a"]=G.array(o.MINE_ID,o.q.astype("int64"))
    coh=read("controller_operator_history"); coh["MINE_ID"]=clean_id(coh.MINE_ID)
    for kind in ("OPERATOR","CONTROLLER"):
        d=coh[["MINE_ID",f"{kind}_START_DT"]].copy(); d["date"]=to_date(d[f"{kind}_START_DT"])
        d=d.dropna().drop_duplicates(["MINE_ID","date"]); first=d.groupby("MINE_ID")["date"].transform("min"); d=d[d.date>first]
        EV[f"{kind.lower()}_change"]=G.array(d.MINE_ID,q_of_date(d.date).astype("int64"))

    EXT=__import__("os").environ.get("EXT")=="1"
    org=mq[(mq.hours>0)&mq.q.between(TRAIN[0],Q("2025Q3") if EXT else HOLD[1])].copy()
    org["period"]=np.select([org.q.between(*TRAIN),org.q.between(*BUFFER),org.q.between(*HOLD)],["train","buffer","holdout"],"other")
    if EXT: org.loc[org.q==Q("2025Q3"),"period"]="untouched"; org=org[(org.q<=Q("2024Q3"))|(org.period=="untouched")]
    else: org=org[org.period!="buffer"]
    mi=G.mines.get_indexer(org.MINE_ID); t=org.q.to_numpy(); tk=lambda a: a[mi,t-G.q0]
    base=pd.DataFrame({"MINE_ID":org.MINE_ID.to_numpy(),"q":t,"period":org.period.to_numpy(),"year":t//4})
    base["Y"]=(tk(Grid.leading(A["serious"],2,4))>0).astype("int8")
    base["Y_fatal"]=(tk(Grid.leading(A["fatal"],2,4))>0).astype("int8")
    hrs8=tk(Grid.trailing(A["hours"],8)); base["hours_w8"]=hrs8

    out={}
    for ver,shift in (("orig",None),("strict",0),("buffer",1)):
        F={}
        def acc_win(sub,w,known_from=None,known_until=None,weight=None):
            """trailing w-quarter count of accident records, point-in-time if shift is not None"""
            s=sub.q.to_numpy()
            if shift is None:
                return tk(Grid.trailing(G.array(sub.MINE_ID,s,weight),w))
            lo=np.maximum(s, (known_from if known_from is not None else sub.qa.to_numpy())-shift)
            hi=s+w-1
            if known_until is not None: hi=np.minimum(hi,known_until-shift-1)
            return tk(G.interval(sub.MINE_ID,lo,hi,weight))
        for w in (8,4):
            T=lambda a: tk(Grid.trailing(a,w))
            hrs=T(A["hours"])
            b={"log_hours":np.log1p(hrs),"employees":T(A["employees"])/w}
            b["deg00"]=acc_win(acc[acc.deg=="00"],w)
            if shift is None:
                for g in ("deg0304","deg0506","deg10"): b[g]=acc_win(acc[acc.deg.isin(DEG_GROUPS[g])],w)
                inj=acc_win(acc[acc.deg.isin(INJ_NF)],w); b["serious"]=acc_win(serious,w)
            else:
                for g in ("deg0304","deg0506","deg10"):
                    sub=acc[acc.deg.isin(DEG_GROUPS[g])]; b[g]=acc_win(sub,w,known_from=np.maximum(sub.qa,sub.qc).to_numpy())
                ninj=acc[acc.deg.isin(INJ_NF|{"02"})]
                # open (severity pending) injuries: received but closing document not yet received
                b["open_inj"]=acc_win(ninj,w,known_until=ninj.qc.where(ninj.qc>-BIG,-BIG).to_numpy()) if False else \
                    tk(G.interval(ninj.MINE_ID,np.maximum(ninj.q,ninj.qa-shift),np.minimum(ninj.q+w-1,np.where(ninj.qc>-BIG,ninj.qc-shift-1,-BIG)),None))
                inj=acc_win(acc[acc.deg.isin(INJ_NF)],w,known_from=np.maximum(acc.loc[acc.deg.isin(INJ_NF),"qa"],acc.loc[acc.deg.isin(INJ_NF),"qc"]).to_numpy())+b["open_inj"]
                s1=serious[serious.deg=="01"]; s2=serious[serious.deg=="02"]
                b["serious"]=acc_win(s1,w)+acc_win(s2,w,known_from=np.maximum(s2.qa,s2.qc).to_numpy())
            b["inj_rate_200k"]=np.where(hrs>0,inj*2e5/np.maximum(hrs,1),0.0)
            b["contractor_docs"]=acc_win(acc[acc.contractor],w)
            for k in ("inspections","insp_hours","violations"): b[k]=T(EV[k])
            b["viol_per_insp"]=b["violations"]/np.maximum(b["inspections"],1)
            b["ss"]=T(EV["ss"]); b["ss_rate"]=b["ss"]/np.maximum(b["violations"],1)
            for k in ("high_neg","orders","s104b","s104d","o107a"): b[k]=T(EV[k])
            if shift is None: b["log_penalty"]=np.log1p(T(G.array(vio.MINE_ID,vio.q,pen)))
            else: b["log_penalty"]=np.log1p(tk(G.interval(vio.MINE_ID,np.maximum(vio.q,vio.qb-shift),vio.q+w-1,pen)))
            b["operator_change"]=(T(EV["operator_change"])>0).astype("int8"); b["controller_change"]=(T(EV["controller_change"])>0).astype("int8")
            b["n_narr"]=acc_win(nar,w); b["narr_mean_chars"]=acc_win(nar,w,weight=nar.text.str.len().to_numpy())/np.maximum(b["n_narr"],1)
            for k,v in b.items(): F[f"B_{k}_w{w}"]=v
        # quarters since last serious record known at t
        n=G.nq
        if shift is None:
            ev=A["serious"]>0; idx=np.where(ev,np.arange(n)[None,:],-10000); last=np.maximum.accumulate(idx,axis=1)
        else:
            kq=np.where(serious.deg.eq("02"),np.maximum(serious.qa,serious.qc),serious.qa)-shift; kq=np.maximum(kq,serious.q)
            M=np.full((len(G.mines),n),-10000,dtype=np.int64); i=G.mines.get_indexer(serious.MINE_ID); kk=np.clip(kq-G.q0,0,n-1)
            np.maximum.at(M,(i,kk),serious.q.to_numpy()-G.q0); last=np.maximum.accumulate(M,axis=1)
        F["B_q_since_serious"]=tk(np.minimum(np.arange(n)[None,:]-last,32))
        pos=A["hours"]>0; first=np.where(pos.any(1),pos.argmax(1),n); F["B_mine_age_q"]=tk(np.maximum(np.arange(n)[None,:]-first[:,None]+1,0))
        F["B_year"]=base.year.to_numpy()
        tot=tk(Grid.trailing(A["hours"],8))
        for sub,g in prod[prod.HOURS_WORKED>0].groupby("SUBUNIT_CD"):
            a=Grid.trailing(G.array(g.MINE_ID,g.q,g.HOURS_WORKED),8); F[f"B_sub{sub}_share"]=np.where(tot>0,tk(a)/np.maximum(tot,1),0.0)
        F=pd.DataFrame(F)
        if shift is None:
            mines=pd.read_parquet(P+"mines.parquet"); mines["MINE_ID"]=clean_id(mines.MINE_ID); mines=mines.drop_duplicates("MINE_ID")
            for c in ["COAL_METAL_IND","CURRENT_MINE_TYPE","STATE","PRIMARY_CANVASS"]:
                mp=mines.set_index("MINE_ID")[c].astype("string").str.strip().str.strip('"')
                F[f"B_cat_{c}"]=base.MINE_ID.map(mp).fillna("missing").astype("category").to_numpy()
        else:
            F["B_cat_STATE"]=pd.Categorical(base.MINE_ID.str.zfill(7).str[:2])
            # coal/metal as last recorded in the production file at or before t
            key=pd.DataFrame({"MINE_ID":base.MINE_ID.astype(str).to_numpy(),"q":base.q,"r":np.arange(len(base))}).sort_values("q")
            src=prod[prod.HOURS_WORKED>0][["MINE_ID","q","COAL_METAL_IND"]].copy(); src["c"]=src.COAL_METAL_IND.astype("string").str.strip().str.strip('"')
            src["MINE_ID"]=src.MINE_ID.astype(str); src=src.drop_duplicates(["MINE_ID","q"]).sort_values("q")
            mg=pd.merge_asof(key,src[["MINE_ID","q","c"]],on="q",by="MINE_ID",direction="backward").sort_values("r")
            F["B_cat_COAL_METAL_IND"]=pd.Categorical(mg.c.fillna("missing").to_numpy())
        out[ver]=F
    return base,out,nar

if __name__=="__main__":
    base,out,nar=build()
    import os
    if os.environ.get("EXT")=="1":
        u=(base.period=="untouched").to_numpy()
        base.loc[u,["MINE_ID","q","Y","Y_fatal"]].to_parquet("/tmp/w/sealed/untouched_outcomes.parquet")  # not read until the spec is frozen
        base.loc[u,["Y","Y_fatal"]]=-1
        base.to_parquet("/tmp/w/ext/base.parquet")
        for k,v in out.items(): v.to_parquet(f"/tmp/w/ext/B_{k}.parquet")
    else:
        base.to_parquet("/tmp/w/base.parquet")
        for k,v in out.items(): v.to_parquet(f"/tmp/w/B_{k}.parquet")
    print(base.groupby("period").agg(n=("q","size")))
