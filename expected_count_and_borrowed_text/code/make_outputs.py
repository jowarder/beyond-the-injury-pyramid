import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
OUT = "/mnt/project-files/revision_v5/expected_count_and_borrowed_text/"
S = json.load(open("s1_results.json")); S = S.get("results", S)
names = list(S)
short = {n: n.replace("Poisson, baseline exposure, pc 0.5 (paper)", "Paper: Poisson, pc 0.5").replace("Exposure: ", "").replace("Negative binomial (NB2)", "NB2") for n in names}
# ---- table
L = ["| Specification | Confirmation OR per SD (95% CI) | Confirmation quintiles Q1–Q5 | Later OR per SD (95% CI) | Later quintiles, paper year handling | Later quintiles, 2022 year effect |", "|---|---|---|---|---|---|"]
for n in names:
    r = S[n]; c, l, l2 = r["confirmation"], r["later"], r["later_year2022"]
    f = lambda h: f"{h['or']:.2f} ({h['lo']:.2f}–{h['hi']:.2f})"
    q = lambda x: " / ".join(f"{v:.2f}" for v in x)
    L.append(f"| {short[n]} | {f(c['H1'])} | {q(c['quintiles'])} | {f(l['H1'])} | {q(l['quintiles'])} | {q(l2['quintiles'])} |")
open(OUT+"table_expected_count_sensitivity.md","w").write("\n".join(L)+"\n")
L2 = ["| Specification | Fatal-only OR per SD (conf.) | Quintile trend OR (conf.) | Pearson dispersion | NB alpha |","|---|---|---|---|---|"]
for n in names:
    r = S[n]; c = r["confirmation"]; e = r["expected_model"]
    L2.append(f"| {short[n]} | {c['fatal']['or']:.2f} ({c['fatal']['lo']:.2f}–{c['fatal']['hi']:.2f}) | {c['trend']['or']:.3f} ({c['trend']['lo']:.3f}–{c['trend']['hi']:.3f}) | {e['pearson_dispersion']:.2f} | {e.get('nb_alpha', float('nan')):.2f} |")
open(OUT+"table_expected_count_extra.md","w").write("\n".join(L2)+"\n")
# ---- figure: expected-count sensitivity
fig, ax = plt.subplots(1, 3, figsize=(15, 0.42*len(names)+2), gridspec_kw={"width_ratios":[1.1,1,1]})
yy = np.arange(len(names))[::-1]
for k, (key, col, lab) in enumerate((("confirmation","#1f4e79","Confirmation mines"),("later_year2022","#c55a11","Later period (2022 year effect)"))):
    o = [S[n][key]["H1"] for n in names]
    ax[0].errorbar([x["or"] for x in o], yy + (0.15 if k==0 else -0.15), xerr=[[x["or"]-x["lo"] for x in o],[x["hi"]-x["or"] for x in o]], fmt="o", color=col, ms=4, capsize=2, label=lab)
ax[0].axvline(1, color="grey", lw=0.8); ax[0].set_xlim(0.55, 1.05); ax[0].axvline(S[names[0]]["confirmation"]["H1"]["or"], color="#1f4e79", lw=0.6, ls=":")
ax[0].set_yticks(yy); ax[0].set_yticklabels([short[n] for n in names], fontsize=8); ax[0].set_xlabel("OR per SD of injury deficit"); ax[0].legend(fontsize=7, loc="lower right"); ax[0].set_title("A. Deficit OR per SD", loc="left", fontsize=10)
cm = plt.cm.viridis(np.linspace(0, 0.9, len(names)))
for i, n in enumerate(names):
    for j, key in enumerate(("confirmation","later_year2022")):
        ax[1+j].plot(range(1,6), S[n][key]["quintiles"], "-o", ms=3, lw=2.5 if i==0 else 1, color="black" if i==0 else cm[i], alpha=1 if i==0 else 0.6, label=short[n] if j==0 else None)
for j, t in enumerate(("B. Quintile ORs, confirmation mines","C. Quintile ORs, later period (2022 year effect)")):
    ax[1+j].set_title(t, loc="left", fontsize=10); ax[1+j].set_xticks(range(1,6)); ax[1+j].set_xticklabels(["Q1\nhighest excess","Q2","Q3","Q4","Q5\nlargest deficit"], fontsize=8)
    ax[1+j].axhline(1, color="grey", lw=0.8); ax[1+j].set_ylim(0.2, 1.3); ax[1+j].set_ylabel("Adjusted OR vs Q1")
ax[1].legend(fontsize=6, loc="lower left", ncol=1)
fig.tight_layout(); fig.savefig(OUT+"figS_expected_count_sensitivity.png", dpi=200)
print("\n".join(L)); print("\n".join(L2))
