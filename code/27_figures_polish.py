"""Polished figures (11 Dec 2026), from the existing result files only; nothing is refitted.

Text paper: fig_pipeline.png (portrait layout), fig1_delta_auprc.png, fig3_dissolution_ladder.png,
            fig4_families_alone.png, fig2_spec_curve.png
Main paper: fig7_study4.png (fig3_dissolution_ladder.png is shared)
Run after 25_figures.py.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
BLUE, GREY, RED, ORANGE, GREEN = "#2a6fbb", "#8a8a8a", "#c0392b", "#c0703a", "#5a9a3a"
ps = json.loads((R / "pseudo_holdouts.json").read_text())
ho = json.loads((R / "holdout_results.json").read_text())
au = json.loads((R / "design_audit.json").read_text())
mech = json.loads((R / "mechanisms.json").read_text())

# ------------------------------------------------------------------ pipeline, portrait
rows = [json.loads(l)["row"] for l in open(R / "llm_raw/qwen3.8_27b/P0_sub.jsonl", encoding="utf-8")]
nd = pd.read_parquet(ROOT / "data/processed/narratives_eligible.parquet", columns=["date"]).loc[rows, "date"]
fig = plt.figure(figsize=(7.5, 9.6))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")


def box(x, y, w, h, fc, txt, fs=9, ec="#666666", color="black", weight="normal"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.003,rounding_size=0.01", fc=fc, ec=ec, lw=0.9))
    ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=fs, color=color, fontweight=weight, linespacing=1.35)


def arr(x0, y0, x1, y1, c="#555555", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2, ls=ls, mutation_scale=11))


def step(y, t):
    ax.text(0.03, y, t, fontsize=10.5, fontweight="bold", va="center")


ax.text(0.5, 0.975, "What the forecasting pipeline does, step by step", ha="center", fontsize=13, fontweight="bold")
step(0.935, "1  Public MSHA data (downloaded 8 Dec 2026)")
srcs = ["Accidents +\nnarratives", "Inspections", "Violations", "107(a)\norders", "Operator\nhistory", "Mines", "Hours and\nemployees"]
for i, s in enumerate(srcs):
    box(0.03 + i * 0.137, 0.855, 0.125, 0.06, "#eeeeee", s, fs=8)
arr(0.5, 0.85, 0.5, 0.815)
step(0.795, "2  Build features for each mine-quarter (predictor window only)")
box(0.03, 0.665, 0.30, 0.11, "#dfe9f5", "B  baseline (67 features)\nexposure, injury and enforcement\nhistory, ownership, report volume", fs=8.5)
box(0.35, 0.665, 0.30, 0.11, "#fbe8d6", "T  text (31), non-serious narratives\nS  style/specificity lexicon\nE  MiniLM embedding drift\nR  dispersion, peer distance", fs=8.5)
box(0.67, 0.665, 0.30, 0.11, "#e3f1e0", "C  narrative safety-climate\nscore (approximation of\nRosen et al.)", fs=8.5)
# timeline
for x0, w, c, t in [(0.20, 0.30, "#c9d9ee", "predictors: quarters t−7 … t"), (0.50, 0.10, "#dddddd", "gap t+1"),
                    (0.60, 0.20, "#f4c7c3", "outcome: t+2 … t+4")]:
    ax.add_patch(plt.Rectangle((x0, 0.605), w, 0.038, fc=c, ec="#666666", lw=0.6))
    ax.text(x0 + w / 2, 0.624, t, ha="center", va="center", fontsize=8)
ax.text(0.5, 0.588, "Outcome: at least one fatality or permanent disability in quarters t+2 to t+4", ha="center", fontsize=8, style="italic")
arr(0.5, 0.575, 0.5, 0.545)
step(0.525, "3  Fit the same estimator to every feature set")
sets_ = ["B", "B+T", "B+C", "B+C+T", "B+T level only", "B+T without R", "B+T without E", "Borrowed text\n(negative controls)"]
for i, s in enumerate(sets_):
    x = 0.03 + (i % 4) * 0.165
    y = 0.445 - (i // 4) * 0.065
    box(x, y, 0.15, 0.05, "#fde2e0" if "Borrowed" in s else "#ffffff", s, fs=8)
box(0.70, 0.38, 0.27, 0.115, BLUE, "LightGBM\n(gradient-boosted trees)\ntuned on 2016–2021 folds,\nthen frozen", fs=8.5,
    color="white", weight="bold", ec=BLUE)
arr(0.68, 0.437, 0.698, 0.437)
arr(0.835, 0.375, 0.835, 0.33)
step(0.31, "4  Predict and evaluate on the locked holdout")
box(0.03, 0.205, 0.29, 0.08, "#ffffff", "Risk score for every mine-quarter\nin the 2024–2025 holdout\n(5,088 mine-quarters, 188 events)", fs=8.3)
arr(0.325, 0.245, 0.355, 0.245)
box(0.36, 0.205, 0.29, 0.08, "#ffffff", "Compare feature sets: ΔAUPRC with\n95% mine-clustered bootstrap CI\n(1,000 draws)", fs=8.3)
arr(0.655, 0.245, 0.685, 0.245)
box(0.69, 0.205, 0.28, 0.08, "#ffffff", "Results: Figure 2", fs=9, weight="bold")
ax.plot([0.03, 0.97], [0.17, 0.17], color="#bbbbbb", lw=0.8, ls="--")
box(0.03, 0.04, 0.94, 0.11, "#f7f7f7",
    "Side check, outside the forecasting models (Figure 2b)\n"
    f"200 randomly sampled non-serious narratives dated {nd.min().year}–{nd.max().year} were read by qwen3.8:27b,\n"
    "gemma4:31b and gpt-oss:20b (run locally via Ollama). Each extracted four facts;\n"
    "their agreement and convergent validity were checked.", fs=8.3)
fig.savefig(F / "fig_pipeline.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ text-paper Figure 3: gain by year
fig, ax = plt.subplots(figsize=(7.0, 3.5))
comps = [("B+T_vs_B", "B+T vs B (text)", BLUE), ("B+C_vs_B", "B+C vs B (climate score)", ORANGE),
         ("B+C+T_vs_B+C", "B+C+T vs B+C", GREEN)]
labels = [str(y["year"]) for y in ps["years"]] + ["Locked holdout\n2024–25"]
hmap = {"B+T_vs_B": ho["H1"], "B+C_vs_B": ho["C_vs_B"], "B+C+T_vs_B+C": ho["H5"]}
n = len(labels)
ax.axvspan(n - 1.5, n - 0.5, color=BLUE, alpha=0.08, lw=0)
ax.text(n - 1, 0.034, "Confirmatory test", ha="center", fontsize=8, fontweight="bold", color=BLUE)
ax.text((n - 2) / 2, 0.034, "Practice years (training period)", ha="center", fontsize=8, color="#555555")
for k, (key, lab, col) in enumerate(comps):
    vals = [y[key] for y in ps["years"]] + [hmap[key]]
    x = np.arange(len(vals)) + (k - 1) * 0.22
    d = np.array([v["delta"] for v in vals])
    ax.errorbar(x, d, yerr=[d - np.array([v["ci95"][0] for v in vals]), np.array([v["ci95"][1] for v in vals]) - d],
                fmt="o", ms=4.5, capsize=2, color=col, label=lab)
ax.axhline(0, color="black", lw=0.8)
ax.axvline(n - 1.5, color="grey", lw=0.6, ls=":")
ax.set_xticks(range(n), labels)
ax.get_xticklabels()[-1].set_fontweight("bold")
ax.set_ylim(-0.042, 0.038)
ax.set_ylabel("Change in AUPRC (95% CI)")
ax.legend(frameon=False, fontsize=8, loc="lower left", ncol=3)
fig.tight_layout()
fig.savefig(F / "fig1_delta_auprc.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ dissolution ladder (Figure S2)
cells = {(c["baseline"], c["timing"], c["split"], c["text"]): c for c in au["cells"]}
steps = [("none", "No baseline"), ("weak", "Exposure\nbaseline (6)"), ("strong", "Full\nbaseline (67)")]
fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), sharex=True,
                         gridspec_kw={"height_ratios": [1, 1]})
for col, (tx, title) in enumerate((("T", "Text features (style + embeddings)"), ("C", "Narrative climate score"))):
    for row, sp in enumerate(("temporal", "random")):
        ax = axes[row, col]
        own = [100 * cells[(b, "forecast", sp, tx)]["rel_lift"] for b, _ in steps]
        don = [100 * cells[(b, "forecast", sp, tx)]["donor_delta_mean"] / cells[(b, "forecast", sp, tx)]["auprc_base"] for b, _ in steps]
        x = np.arange(3)
        b1 = ax.bar(x - 0.2, own, 0.38, color=BLUE, label="Mine's own text")
        b2 = ax.bar(x + 0.2, don, 0.38, color="#bbbbbb", label="Borrowed text (other mines)")
        for bars in (b1, b2):
            for bb in bars:
                v = bb.get_height()
                ax.text(bb.get_x() + bb.get_width() / 2, v + (6 if v >= 0 else -6), f"{v:+.0f}%" if abs(v) >= 10 else f"{v:+.1f}%",
                        ha="center", va="bottom" if v >= 0 else "top", fontsize=7.2)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_ylim(-40, 320)
        ax.set_xticks(x, [s for _, s in steps], fontsize=8)
        if col == 0:
            ax.set_ylabel(("Temporal split\n(forecast later years)" if sp == "temporal" else "Random split") + "\nrelative AUPRC lift (%)", fontsize=8)
        if row == 0:
            ax.set_title(title, fontsize=9.5, fontweight="bold")
axes[0, 0].legend(frameon=False, fontsize=7.5, loc="upper right")
fig.text(0.5, 0.01, "Baseline the text is added to (stronger to the right)", ha="center", fontsize=8.5)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(F / "fig3_dissolution_ladder.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ text Figure 5: families alone
ab = au["ablation"]["families"]
lab = [f"{k} ({ab[k]['n_features']})" for k in ab] + ["text features (31)"]
vals = [ab[k]["auprc_alone"] for k in ab] + [mech["text_only"]["auprc"]]
o = np.argsort(vals)
fig, ax = plt.subplots(figsize=(6.6, 3.4))
yy = np.arange(len(o))
ax.barh(yy, np.array(vals)[o], color=[ORANGE if "text" in lab[i] else BLUE for i in o], height=0.7)
for y_, i in zip(yy, o):
    ax.text(vals[i] - 0.002, y_, f"{vals[i]:.3f}", va="center", ha="right", fontsize=7.5, color="white", fontweight="bold")
full, base = au["ablation"]["auprc_full_B"], mech["text_only"]["base_rate"]
ax.axvline(full, color="black", lw=0.9, ls="--")
ax.axvline(base, color="grey", lw=0.9, ls=":")
ax.set_yticks(yy, np.array(lab)[o])
ax.set_ylim(-0.6, len(o) + 0.6)
ax.text(full, len(o) - 0.1, f"full baseline\n{full:.3f}", ha="center", fontsize=7.5, va="bottom")
ax.text(base, len(o) - 0.1, f"base rate\n{base:.3f}", ha="center", fontsize=7.5, va="bottom", color="#555555")
ax.set_xlim(0, 0.185)
ax.set_xlabel("AUPRC when the family is used alone, practice years 2019–2022")
fig.tight_layout()
fig.savefig(F / "fig4_families_alone.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ Figure B1: specification curve
sc = sorted(ho["spec_curve"], key=lambda s: s["rel_lift"])
oc = {"Y": ("Fatality or permanent disability (primary)", BLUE), "Y_fatal": ("Fatality only", RED),
      "Y_cluster": ("Two or more serious events", ORANGE), "Y_immed": ("Immediately reportable accident", GREEN)}
mk = {"lightgbm": "o", "logit": "^"}
fig, (ax, axt) = plt.subplots(2, 1, figsize=(7.2, 4.6), sharex=True, gridspec_kw={"height_ratios": [4, 0.6]})
for i, s in enumerate(sc):
    ax.scatter(i, 100 * s["rel_lift"], marker=mk[s["learner"]], s=34 if s["outcome"] == "Y" else 26,
               facecolor=oc[s["outcome"]][1] if s["form"] == "level+drift" else "white", edgecolor=oc[s["outcome"]][1], lw=1.1, zorder=3)
    if abs(s["rel_lift"]) > 0.3 and (i == 0 or i >= len(sc) - 2):
        ax.annotate(f"{s['events']} events", (i, 100 * s["rel_lift"]), xytext=(6 if i < 16 else -6, 0), textcoords="offset points",
                    ha="left" if i < 16 else "right", va="center", fontsize=7)
ax.axhline(0, color="black", lw=0.8)
ax.axhspan(-5, 5, color="#999999", alpha=0.12, lw=0)
ax.text(len(sc) - 0.5, 6, "±5%", fontsize=7, color="#555555", ha="right")
ax.set_ylabel("Relative AUPRC lift\nof B+T over B (%)")
h = [Line2D([], [], ls="", marker="s", color=c, label=l) for l, c in oc.values()]
h += [Line2D([], [], ls="", marker="o", color="black", label="LightGBM"), Line2D([], [], ls="", marker="^", color="black", label="Logistic"),
      Line2D([], [], ls="", marker="o", mfc="white", mec="black", label="Text level only (hollow)")]
ax.legend(handles=h, frameon=False, fontsize=7, loc="upper left", ncol=2)
for i, s in enumerate(sc):
    axt.scatter(i, 1, marker="s", s=14, color="black" if s["population"].startswith("primary") else "#bbbbbb")
axt.set_yticks([1], ["Population: ≥3 reports (black)\nor ≥1 report (grey)"], fontsize=7)
axt.set_ylim(0.5, 1.5)
axt.spines["left"].set_visible(False)
axt.set_xlabel("32 specifications, ranked by relative lift")
axt.set_xticks([])
fig.tight_layout()
fig.savefig(F / "fig2_spec_curve.png", dpi=300)
plt.close(fig)

# ------------------------------------------------------------------ main-paper Figure 2: Study 4
d4 = json.loads((R / "study4_discovery.json").read_text())["discovery_train"]
c4 = json.loads((R / "study4_confirmation.json").read_text())
S4 = [d4, c4["confirmation_mines_train"], c4["all_mines_2024_holdout_period"]]
rws = [("No-injury accidents\n(no exposure terms)", "H11a_NI_no_exposure", False),
       ("No-injury accidents\n(with exposure terms)", "H11b_NI_with_exposure", False),
       ("Minor injuries\n(no exposure terms)", "MI_no_exposure_descriptive", False),
       ("Minor injuries\n(with exposure terms)", "H11c_MI_with_exposure", True),
       ("Detected reporting noncompliance\n(30 CFR 50.20 citation)", "H9", False)]
sets = [("Discovery", "#999999", "o"), ("Confirmation", BLUE, "s"), ("Later period", ORANGE, "D")]
fig, ax = plt.subplots(figsize=(9.2, 5.0))
fig.subplots_adjust(left=0.25, right=0.66, top=0.92, bottom=0.2)
ax.axvspan(0.55, 1, color=BLUE, alpha=0.06, lw=0)
ax.axvspan(1, 2.8, color=RED, alpha=0.06, lw=0)
ax.axvline(1, color="grey", lw=0.8)
for i, (lab, key, head) in enumerate(rws):
    y = len(rws) - i
    for k, s in enumerate(S4):
        r = s[key]
        v = (r["or"], r["ci95"][0], r["ci95"][1])
        yy = y + (1 - k) * 0.25
        ax.errorbar(v[0], yy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=sets[k][2], color=sets[k][1], ms=4, capsize=2,
                    label=(sets[k][0] + (" mines" if k < 2 else " (2024–25), all mines")) if i == 0 else None)
        ax.text(2.9, yy, f"{sets[k][0]}: {v[0]:.2f} ({v[1]:.2f}–{v[2]:.2f})", fontsize=7, va="center", fontweight="bold" if head else "normal")
ax.set_xscale("log")
ax.set_xlim(0.55, 2.8)
ax.set_xticks([0.6, 0.8, 1, 1.5, 2, 2.5], ["0.6", "0.8", "1", "1.5", "2", "2.5"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks(range(len(rws), 0, -1), [r[0] for r in rws], fontsize=8)
for t, (_, _, head) in zip(ax.get_yticklabels(), rws):
    if head:
        t.set_fontweight("bold")
ax.set_ylim(0.4, len(rws) + 0.6)
ax.text(0.98, 1.01, "← Lower odds", ha="right", fontsize=7.5, color=BLUE, transform=ax.get_xaxis_transform())
ax.text(1.02, 1.01, "Higher odds →", ha="left", fontsize=7.5, color=RED, transform=ax.get_xaxis_transform())
ax.text(2.9, len(rws) + 0.75, "OR (95% CI)", fontsize=8, fontweight="bold")
ax.set_xlabel("Odds ratio for a serious injury 6–12 months later (95% CI, log scale);\nper SD of log count, or cited vs not cited")
ax.legend(frameon=False, fontsize=7.5, loc="upper center", bbox_to_anchor=(0.75, -0.17), ncol=3)
fig.savefig(F / "fig7_study4.png", dpi=300)
plt.close(fig)
print("ok")
