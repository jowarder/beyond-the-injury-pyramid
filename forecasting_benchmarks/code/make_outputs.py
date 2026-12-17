import json, numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
W='/tmp/w/'; O='/mnt/project-files/revision_v5/critical_fixes/'
R={v:json.load(open(W+f'res_{v}.json')) for v in ('orig','strict','buffer','immutable')}
U=json.load(open(O+'untouched/untouched_results.json'))
ORDER=['Random','Hours worked','Minor-injury count','Exposure-adjusted excess','Prior serious injuries','Logistic, 6 count terms','Logistic, full B','LightGBM B','LightGBM B+T']
POPS={'FULL':'Full eligible population, 2024–25','NARR':'Narrative subset (≥3 reports), 2024–25','ALL':'All mine-quarters with hours > 0, 2024–25'}
f2=lambda x:f'{x:.3f}'; f1=lambda x:f'{x:.1f}'
def rows(r,label,ver):
    out=[]
    for m in ORDER:
        if m not in r['point']: continue
        p=r['point'][m]; c=r['ci95'][m]; cal=r.get('calibration',{}).get(m)
        out.append({'Population':label,'Features':ver,'Model':m,'N':r['n'],'Events':r['events'],'Prevalence':f"{r['prevalence']:.4f}",
            'AUROC (95% CI)':f"{f2(p['auroc'])} ({f2(c['auroc'][0])}–{f2(c['auroc'][1])})",
            'AUPRC (95% CI)':f"{f2(p['auprc'])} ({f2(c['auprc'][0])}–{f2(c['auprc'][1])})",
            'Top-1% lift (95% CI)':f"{f1(p['lift_top1'])} ({f1(c['lift_top1'][0])}–{f1(c['lift_top1'][1])})",'Top-1% recall':f2(p['recall_top1']),
            'Top-5% lift (95% CI)':f"{f1(p['lift_top5'])} ({f1(c['lift_top5'][0])}–{f1(c['lift_top5'][1])})",'Top-5% recall':f2(p['recall_top5']),
            'Calibration slope':f2(cal['cal_slope']) if cal else 'n/a (ranking rule)','O/E':f2(cal['O_E']) if cal else 'n/a',
            'ΔAUPRC vs LightGBM B (95% CI)': ('ref' if m=='LightGBM B' else (lambda d:f"{d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f}")(r['diff_vs_LightGBM_B'][m]['auprc']) if m in r['diff_vs_LightGBM_B'] else '')})
    return out
T=[]
for ver,lab in (('strict','Point-in-time (end of t)'),('orig','2026 snapshot')):
    for pn in ('FULL','NARR','ALL'): T+=rows(R[ver][pn],POPS[pn],lab)
    T+=rows(U[ver],'Untouched check: 2025Q3 origins, outcomes Jan–Sep 2026',lab)
T=pd.DataFrame(T); T.to_csv(O+'table_benchmarks.csv',index=False)
# narrative subset: same rows, full-population model vs subset models
ov=[]
for ver in ('strict','orig'):
    r=R[ver]['NARR_overlap']
    for m,p in r['point'].items():
        c=r['ci95'][m]; ov.append({'Features':ver,'Model':m,'N':r['n'],'Events':r['events'],'AUROC':f2(p['auroc']),'AUPRC (95% CI)':f"{f2(p['auprc'])} ({f2(c['auprc'][0])}–{f2(c['auprc'][1])})",'Top-1% lift':f1(p['lift_top1']),'Top-5% lift':f1(p['lift_top5'])})
pd.DataFrame(ov).to_csv(O+'table_narrative_subset_models.csv',index=False)
# leakage versions
L=[]
for ver,lab in (('orig','2026 snapshot (as in paper)'),('buffer','Point-in-time, end of t+1'),('strict','Point-in-time, end of t'),('immutable','Point-in-time, end of t, without modifiable enforcement fields')):
    for pn in ('FULL','NARR'):
        r=R[ver][pn]
        for m in ('Logistic, full B','LightGBM B','LightGBM B+T'):
            if m not in r['point']: continue
            p=r['point'][m]; c=r['ci95'][m]
            row={'Feature version':lab,'Population':pn,'Model':m,'AUROC':f2(p['auroc']),'AUPRC (95% CI)':f"{f2(p['auprc'])} ({f2(c['auprc'][0])}–{f2(c['auprc'][1])})",'Top-1% lift':f1(p['lift_top1']),'Top-5% lift':f1(p['lift_top5'])}
            if m=='LightGBM B+T': d=r['diff_vs_LightGBM_B'][m]['auprc']; row['Text ΔAUPRC (95% CI)']=f"{p['auprc']-r['point']['LightGBM B']['auprc']:+.4f} ({d['ci95'][0]:+.3f} to {d['ci95'][1]:+.3f})"
            L.append(row)
pd.DataFrame(L).to_csv(O+'table_leakage_versions.csv',index=False)
with open(O+'TABLES.md','w') as f:
    f.write('# Results tables: critical fixes (Issues 1–3)\n\nAll CIs: 1,000 mine-clustered bootstrap draws. Lift = precision in the top k% ÷ prevalence. Calibration slope from logistic recalibration (1 = ideal); O/E = observed ÷ mean predicted. Ranking rules have no calibration.\n\n')
    for (pop,feat),g in T.groupby(['Population','Features'],sort=False):
        f.write(f"## {pop}: {feat} features\n\nN = {g.N.iloc[0]:,}, events = {g.Events.iloc[0]}, prevalence = {g.Prevalence.iloc[0]}\n\n")
        f.write(g.drop(columns=['Population','Features','N','Events','Prevalence']).to_markdown(index=False)+'\n\n')
    f.write('## Narrative subset: subset-trained models vs the full-population model (same rows)\n\n'+pd.DataFrame(ov).to_markdown(index=False)+'\n\n')
    f.write('## Leakage audit: model performance under each feature version, 2024–25\n\n'+pd.DataFrame(L).fillna('').to_markdown(index=False)+'\n')
# ---------------- figures
BLUE,ORANGE,GREY,INK,INK2='#257de0','#f47230','#9c9c9c','#191919','#666666'
plt.rcParams.update({'font.size':9,'axes.edgecolor':'#cccccc','axes.labelcolor':INK,'xtick.color':INK2,'ytick.color':INK})
def ladder(metric,fname,xlabel,ref):
    panels=[('FULL',R,'Full eligible population\n42,687 mine-quarters, 0.81% positive'),('NARR',R,'Narrative subset (≥3 reports)\n5,088 mine-quarters, 3.7% positive'),('UNT',None,'Untouched check (outcomes 2026)\n7,132 mine-quarters, 0.77% positive')]
    fig,axs=plt.subplots(1,3,figsize=(11,4.2),sharey=True)
    for ax,(pn,_,title) in zip(axs,panels):
        models=[m for m in ORDER if m in (U['strict']['point'] if pn=='UNT' else R['strict'][pn]['point'])]
        for j,(ver,col,lab) in enumerate((('orig',BLUE,'2026 snapshot features'),('strict',ORANGE,'Point-in-time features'))):
            r=U[ver] if pn=='UNT' else R[ver][pn]
            for i,m in enumerate(models):
                y=len(ORDER)-1-ORDER.index(m)+(0.17 if j==0 else -0.17)
                v=r['point'][m][metric]; lo,hi=r['ci95'][m][metric]
                ax.plot([lo,hi],[y,y],color=col,lw=2,solid_capstyle='round'); ax.plot(v,y,'o',color=col,ms=6,mec='white',mew=1.5,label=lab if i==0 else None)
        if ref=='prev':
            pv=(U['strict'] if pn=='UNT' else R['strict'][pn])['prevalence']; ax.axvline(pv,color=GREY,lw=1,ls='--'); ax.text(pv,len(ORDER)-0.4,' prevalence',color=INK2,fontsize=7.5,va='bottom')
        else: ax.axvline(ref,color=GREY,lw=1,ls='--')
        ax.set_title(title,fontsize=9,color=INK,loc='left'); ax.set_xlabel(xlabel); ax.grid(axis='x',color='#eeeeee'); ax.set_axisbelow(True)
        for s in ('top','right'): ax.spines[s].set_visible(False)
    axs[0].set_yticks(range(len(ORDER))); axs[0].set_yticklabels(ORDER[::-1]); axs[0].set_ylim(-0.7,len(ORDER)-0.2)
    axs[0].legend(loc='lower right',frameon=False,fontsize=8)
    fig.tight_layout(); fig.savefig(O+fname,dpi=200); plt.close(fig)
ladder('auprc','fig_benchmarks_auprc.png','AUPRC (95% mine-clustered CI)','prev')
ladder('auroc','fig_benchmarks_auroc.png','AUROC (95% mine-clustered CI)',0.5)
ladder('lift_top1','fig_benchmarks_top1_lift.png','Top-1% lift (95% mine-clustered CI)',1.0)
print('ok')
