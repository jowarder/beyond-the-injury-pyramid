import json, csv, numpy as np
D='/home/user/yorio/'
L={v:json.load(open(D+f'res_{v}_ladder.json')) for v in ('orig','strict')}
S={v:json.load(open(D+f'res_{v}_confirmation.json')) for v in ('orig','strict')}
LAB={"raw":"Raw (indicator only)","+size":"+ Size (log employees, squared)","+commodity":"+ Commodity{x}",
     "+exposure":"+ Exposure (log hours worked, squared)","+time":"+ Year","+state":"+ State","+prior":"+ Prior serious injury (full model = Table 1)",
     "all but size/exposure":"Full model without size and exposure terms (= Table 1, no exposure terms)","hours only (Yorio control)":"Hours worked only (the control used by Yorio et al., 2020)"}
f=lambda r:f"{r['or']:.2f} ({r['lo']:.2f}–{r['hi']:.2f})"
ret=lambda r,raw:f"{100*r['beta']/raw['beta']:.0f}%"
def ladder_table(v,ind):
    x=" and coal/metal" if v=="strict" else ", mine type and canvass"
    x=" (coal versus metal/nonmetal, production file)" if v=="strict" else " (coal/metal), mine type and canvass"
    rows=["| Step | Discovery mines | Confirmation mines | Later period | Share of raw log OR retained (confirmation) |","|---|---|---|---|---|"]
    raw=L[v]["confirmation_"+ind][0]
    for i,r in enumerate(L[v]["confirmation_"+ind]):
        st=r["step"]; lab=LAB[st].format(x=x)
        if v=="strict": lab=lab.replace("(full model = Table 1)","(full model)").replace("(= Table 1, no exposure terms)","")
        if i==7: rows.append("| *Reference specifications* | | | | |")
        cells=[f(L[v][s+"_"+ind][i]) for s in ("discovery","confirmation","later")]
        rows.append(f"| {lab} | "+" | ".join(cells)+f" | {ret(r,raw)} |")
    return "\n".join(rows)
n=L["orig"]["n"]
out=[]
out.append("# Stepwise covariate attenuation of the count associations (Yorio-style decomposition)\n")
out.append(f"Generated 17 December 2026 by `code/ladder.py` (this folder). Same population and splits as Table 1: mine-quarters with at least 10,000 hours in the eight-quarter window; discovery mines n = {n['discovery'][0]:,} ({n['discovery'][2]:,} positive), confirmation mines n = {n['confirmation'][0]:,} ({n['confirmation'][2]:,}), later period n = {n['later'][0]:,} ({n['later'][2]:,}). Outcome: any degree 01–02 injury in quarters t+2 to t+4. Each cell is a separate logistic regression; OR per standard deviation of the log(1 + count), standardised on discovery mines; 95% CIs mine-clustered. Groups are added cumulatively, top to bottom. Logistic regression only; no LightGBM model was refitted.\n")
out.append("The snapshot version reproduces Table 1 exactly (confirmation mines: minor injuries 2.13 → 1.35; no-injury accidents 1.29 → 1.05).\n")
for t,(v,ind,title) in enumerate([("orig","MI","minor injuries (degrees 03–06), 2026-snapshot descriptors (as Table 1)"),("orig","NI","no-injury accidents (degree 00), 2026-snapshot descriptors (as Table 1)"),("strict","MI","minor injuries, point-in-time counts and descriptors (end of quarter t)"),("strict","NI","no-injury accidents, point-in-time counts and descriptors")]):
    out.append(f"\n**Table S10{'abcd'[t]}.** Stepwise attenuation, {title}.\n\n"+ladder_table(v,ind)+"\n")
    if v=="strict" and t==2: out[-1]+="\nPoint-in-time version: commodity from the quarterly production file; mine type and canvass are not available point-in-time and are omitted; state from the MINE_ID prefix; minor-injury counts exclude injuries whose closing report had not arrived by the origin.\n"
# Shapley
G=["size","commodity","exposure","time","state","prior"]; GL={"size":"Size (employees)","commodity":"Commodity / operation type","exposure":"Exposure (hours worked)","time":"Year","state":"State","prior":"Prior serious injury"}
out.append("\n**Table S11.** Order-free attribution of the attenuation, confirmation mines. The Shapley value averages each group's reduction in the log OR over all 720 orders in which the six groups could be added (64 fitted models per indicator and version). Shares are of the total fall from the raw to the full model. \"Alone\" is the fall when the group is the only covariate; \"last\" is the fall when it is added to the other five. Shapley values sum to the total.\n")
out.append("| Group | Minor injuries, snapshot | Minor injuries, point-in-time | No-injury accidents, snapshot | No-injury accidents, point-in-time |\n|---|---|---|---|---|")
def sh(v,ind,g):
    s=S[v][f"shapley_{ind}"]; tot=s["raw"]-s["full"]; return f"{100*s['drop_by_group'][g]/tot:.0f}% (alone {s['alone'][g]:.2f}; last {s['last'][g]:.2f})"
for g in G: out.append(f"| {GL[g]} | "+" | ".join(sh(v,i,g) for i in ("MI","NI") for v in ("orig","strict"))+" |")
def comb(v,ind): s=S[v][f"shapley_{ind}"]; tot=s["raw"]-s["full"]; return f"{100*(s['drop_by_group']['size']+s['drop_by_group']['exposure'])/tot:.0f}%"
out.append("| *Size and exposure together* | "+" | ".join(comb(v,i) for i in ("MI","NI") for v in ("orig","strict"))+" |")
def tot(v,ind): s=S[v][f"shapley_{ind}"]; return f"{s['raw']:.2f} → {s['full']:.2f}"
out.append("| *Log OR, raw → full* | "+" | ".join(tot(v,i) for i in ("MI","NI") for v in ("orig","strict"))+" |")
out.append("\nDecompositions of a logistic coefficient mix confounding with rescaling (non-collapsibility of the OR), so shares describe sensitivity to specification, not causal pathways.\n")
# Yorio window
yn=L["orig"]["yorio_window_n"]
out.append(f"\n**Table S12.** Closer to the Yorio et al. (2020) design: origins in 2006–2017 only, training-period mine-quarters with at least 10,000 window hours (n = {yn[0]:,} mine-quarters at {yn[1]:,} mines; {yn[2]:,} with a serious injury, {yn[3]:,} with a fatality in the outcome window). OR (95% CI) per SD of the log count.\n")
out.append("| Indicator and outcome | Raw | Hours worked only | Full model (snapshot) | Full model (point-in-time) |\n|---|---|---|---|---|")
for k,lab in (("Y_NI","No-injury accidents → serious injury"),("Y_fatal_NI","No-injury accidents → fatality"),("Y_MI","Minor injuries → serious injury"),("Y_fatal_MI","Minor injuries → fatality")):
    a=L["orig"]["yorio_window"][k]; b=L["strict"]["yorio_window"][k]
    out.append(f"| {lab} | {f(a[0])} | {f(a[1])} | {f(a[2])} | {f(b[2])} |")
out.append("\nRaw and hours-only columns use snapshot counts (point-in-time values are in `yorio_ladder_all_estimates.csv`). The full model contains all six covariate groups. Yorio et al. analysed establishment-years with counts of reported events; we keep the quarterly origins, eight-quarter windows, log counts and 10,000-hour floor, so this is an approximation of their design, not a replication.\n")
open(D+'out/TABLES_S10_S12_yorio_ladder.md','w').write("\n".join(out))
# condensed main-text table
c=["**Table 3.** Where the count associations attenuate. Confirmation mines (n = 333,255; 3,571 positive). OR (95% CI) per SD of the log count; covariate groups added cumulatively; mine-clustered CIs. Full stepwise results, point-in-time counts and an order-free attribution are in Tables S10–S12.\n",
   "| Covariates | Minor injuries | No-injury accidents |","|---|---|---|"]
cm=L["orig"]["confirmation_MI"]; cn=L["orig"]["confirmation_NI"]
for i,lab in [(0,"None (raw)"),(8,"Hours worked only (as in Yorio et al., 2020)"),(1,"Size (employees)"),(2,"+ commodity, mine type, canvass"),(3,"+ hours worked"),(6,"+ year, state, prior serious injury (Table 1)")]:
    c.append(f"| {lab} | {f(cm[i])} | {f(cn[i])} |")
c.append(f"| Share of raw log OR retained | {ret(cm[6],cm[0])} | {ret(cn[6],cn[0])} |")
c.append(f"| Share of attenuation from size and hours together (order-free) | {comb('orig','MI')} | {comb('orig','NI')} |")
open(D+'out/TABLE3_condensed.md','w').write("\n".join(c)+"\n")
# csv
with open(D+'out/yorio_ladder_all_estimates.csv','w',newline='') as fh:
    w=csv.writer(fh); w.writerow(["version","sample","indicator","step","or","ci_lo","ci_hi","beta","se","p","n_params"])
    for v in L:
        for k,rows in L[v].items():
            if k in("version","n","yorio_window_n"): continue
            if k=="yorio_window":
                for kk,rr in rows.items():
                    for r in rr: w.writerow([v,"2006-2017_"+kk.split("_")[0] if kk.startswith("Y_N") or kk.startswith("Y_M") else "2006-2017_fatal",kk.split("_")[-1],r["step"],r["or"],r["lo"],r["hi"],r["beta"],r["se"],r["p"],r["k"]])
                continue
            s,ind=k.split("_")
            for r in rows: w.writerow([v,s,ind,r["step"],r["or"],r["lo"],r["hi"],r["beta"],r["se"],r["p"],r["k"]])
print("\n".join(c)); print("\n".join(out))
