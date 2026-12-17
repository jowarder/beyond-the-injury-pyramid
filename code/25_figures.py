"""Figures (10 Dec 2026). Reads only existing result files; no model is refitted.

Also draws: fig_pipeline.png, fig2_model_summary.png, fig2b_llm_substudy.png (not used in the final paper)
Used in the paper: fig5_forest.png (Figure S1) and fig6_quintiles.png (Figure 1)
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.patches import FancyBboxPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
R, F = ROOT / "results", ROOT / "paper" / "figures"
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "font.family": "DejaVu Sans"})
BLUE, GREY, RED, ORANGE = "#2a6fbb", "#7f7f7f", "#c0392b", "#c0703a"

# ---------------------------------------------------------------- Figure 2: model summary
h = json.loads((R / "holdout_results.json").read_text())
rows = [  # label, description, delta, lo, hi, kind
    ("B+T", "vs B  (primary H1)", h["H1"]["delta"], *h["H1"]["ci95"], "primary"),
    ("B+C", "vs B", h["C_vs_B"]["delta"], *h["C_vs_B"]["ci95"], "secondary"),
    ("B+C+T", "vs B+C  (H5)", h["H5"]["delta"], *h["H5"]["ci95"], "secondary"),
    ("B+T", "vs B+T level only  (H2)", h["H2"]["delta"], *h["H2"]["ci95"], "secondary"),
    ("B+T", "vs B+T without R  (H3)", h["H3"]["remove_R"]["delta"], *h["H3"]["remove_R"]["ci95"], "secondary"),
    ("B+T", "vs B+T without E  (H3)", h["H3"]["remove_E"]["delta"], *h["H3"]["remove_E"]["ci95"], "secondary"),
    ("B+T*", "borrowed-mine text vs B  (H4)", h["H4"]["shuffled_delta_mean"], None, h["H4"]["shuffled_delta_p95"], "control"),
    ("B+T*", "borrowed-quarter text vs B", h["A4_time_permutation"]["shuffled_delta_mean"], None,
     h["A4_time_permutation"]["shuffled_delta_p95"], "control"),
]
col = {"primary": BLUE, "secondary": GREY, "control": RED}
fig, ax = plt.subplots(figsize=(8.6, 4.6))
fig.subplots_adjust(left=0.30, right=0.70, top=0.84, bottom=0.30)
xl = (-0.032, 0.032)
ax.axvspan(xl[0], 0, color="#2e8b57", alpha=0.07, lw=0)
ax.axvspan(0, xl[1], color=RED, alpha=0.07, lw=0)
ax.axvline(0, color="black", lw=0.9)
n = len(rows)
for i, (lab, desc, d, lo, hi, kind) in enumerate(rows):
    y = n - i
    c = col[kind]
    if lo is not None:
        ax.errorbar(d, y, xerr=[[d - lo], [hi - d]], fmt="o", color=c, ms=6 if kind == "primary" else 5, capsize=3,
                    lw=1.6 if kind == "primary" else 1)
        txt = f"{d:+.4f} ({lo:+.4f} to {hi:+.4f})"
    else:
        ax.plot([d, hi], [y, y], color=c, lw=1, ls=":")
        ax.plot(d, y, "D", mfc="white", mec=c, ms=5)
        ax.plot(hi, y, "|", color=c, ms=8)
        txt = f"{d:+.4f} (mean; 95th pct {hi:+.4f})"
    w = "bold" if kind == "primary" else "normal"
    ax.text(xl[0] - 0.002, y, f"{lab}  {desc}", ha="right", va="center", fontsize=8.5, fontweight=w, color=c if kind != "secondary" else "black")
    ax.text(xl[1] + 0.002, y, txt, ha="left", va="center", fontsize=8, fontweight=w)
ax.text(xl[1] + 0.002, n + 0.8, "ΔAUPRC (95% CI)", ha="left", va="center", fontsize=8.5, fontweight="bold")
ax.set_xlim(*xl)
ax.set_ylim(0.4, n + 0.75)
ax.set_yticks([])
ax.spines["left"].set_visible(False)
ax.text(xl[0] + 0.001, n + 0.45, "← Added features HURT", fontsize=8, color="#2e8b57", va="center")
ax.text(xl[1] - 0.001, n + 0.45, "Added features HELP →", fontsize=8, color=RED, va="center", ha="right")
ax.set_xlabel("Change in AUPRC on the locked 2024–2025 holdout (5,088 mine-quarters, 188 events)")
fig.suptitle("What each forecasting model tested and what it found", fontweight="bold", x=0.5, y=0.97)
fig.text(0.5, 0.905, "All rows use gradient-boosted trees (LightGBM), same configuration; rows differ only by feature set.",
         ha="center", fontsize=8.5, style="italic")
fig.text(0.04, 0.035,
         "Definitions:  B = structured baseline (67 features: exposure, injury and enforcement history, ownership, report volume).\n"
         "T = text features from non-serious narratives: S = style/specificity lexicon, E = embedding drift, R = dispersion and peer distance.\n"
         "C = narrative safety-climate score.  Whiskers: 95% mine-clustered bootstrap CI (1,000 draws).\n"
         "* Negative controls: text swapped in from another mine in the same state, sector and quarter (borrowed-mine) or from the same mine\n"
         "  in other quarters (borrowed-quarter); diamond = mean of 20 shuffles, tick = 95th percentile (no bootstrap CI computed).",
         fontsize=7.3, va="bottom", bbox=dict(boxstyle="round,pad=0.5", fc="#f5f5f5", ec="#bbbbbb"))
fig.savefig(F / "fig2_model_summary.png", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- Figure 2b: LLM substudy
L = json.loads((R / "llm_substudy.json").read_text())
models = [("qwen3.8:27b", "Alibaba (Qwen)", "27B", "#d9e8f7"), ("gemma4:31b", "Google (Gemma)", "31B", "#e3f1e0"),
          ("gpt-oss:20b", "OpenAI (open weights)", "20B", "#fbe8d6")]
calls = sum(v["attempted"] for v in L["calls"].values())
valid = calls - sum(v["invalid_after_retries"] for v in L["calls"].values())
binfacts = ["uncertainty", "equipment_id", "corrective_action"]
agr = [L["pairs"][m][f]["agreement"] for m in L["pairs"] for f in binfacts]
ac1 = [L["pairs"][m][f]["ac1"] for m in L["pairs"] for f in binfacts]
ce = L["convergent_equipment"]["qwen3.8:27b"]


def box(ax, x, y, w, hh, fc, text, fs=8.5, bold_first=True):
    ax.add_patch(FancyBboxPatch((x, y), w, hh, boxstyle="round,pad=0.003,rounding_size=0.012", fc=fc, ec="#666666", lw=0.8))
    lines = text.split("\n")
    ax.text(x + w / 2, y + hh / 2, "\n".join(lines), ha="center", va="center", fontsize=fs, linespacing=1.45)
    if bold_first:
        pass


fig = plt.figure(figsize=(8.6, 6.0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.text(0.5, 0.96, "Local LLMs used in the validity substudy", ha="center", fontsize=12, fontweight="bold")
ax.text(0.5, 0.925, f"Each model read the same {L['n_common']} randomly sampled non-serious MSHA narratives from the training period (2001–2022)",
        ha="center", fontsize=8.5)
for k, (m, dev, size, fc) in enumerate(models):
    x = 0.04 + k * 0.315
    box(ax, x, 0.71, 0.29, 0.18, fc,
        "\n" + dev + ", " + size + " parameters\nrun locally via Ollama\ntemperature 0, fixed seed\nJSON-schema-constrained output")
    ax.text(x + 0.145, 0.855, m, ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax.annotate("", xy=(x + 0.145, 0.62), xytext=(x + 0.145, 0.705), arrowprops=dict(arrowstyle="->", color="#555555"))
box(ax, 0.04, 0.45, 0.92, 0.17, "#f2f2f2",
    "$\\bf{Four\\ facts\\ extracted\\ from\\ each\\ narrative}$\n"
    "1. Causes (count)      2. Explicit uncertainty (yes/no)      3. Equipment identifier named (yes/no)      4. Corrective action (yes/no)")
ax.annotate("", xy=(0.5, 0.36), xytext=(0.5, 0.445), arrowprops=dict(arrowstyle="->", color="#555555"))
box(ax, 0.04, 0.12, 0.92, 0.24, "#eef3fb",
    "$\\bf{What\\ the\\ substudy\\ found}$\n"
    f"{valid}/{calls} calls returned valid output\n"
    f"Agreement with qwen3.8:27b on the yes/no facts: {min(agr)*100:.1f}–{max(agr)*100:.0f}%   (Gwet's AC1 {min(ac1):.2f}–{max(ac1):.2f})\n"
    f"Fleiss' kappa across all three: uncertainty {L['fleiss_kappa']['uncertainty']:.2f}, equipment {L['fleiss_kappa']['equipment_id']:.2f}, corrective action {L['fleiss_kappa']['corrective_action']:.2f}\n"
    f"Convergent validity: {ce['share_with_coded_model_no_if_flagged']*100:.0f}% of narratives flagged as naming equipment had an MSHA-coded\n"
    f"equipment model number, against {ce['share_with_coded_model_no_if_not']*100:.0f}% of the rest (qwen3.8:27b)")
ax.text(0.5, 0.055, "These LLMs were used only for this validity substudy; forecasting models use LightGBM + MiniLM.",
        ha="center", fontsize=8.5, style="italic", color="#333333")
pass  # superseded by code/26_fig2b_approved.py
plt.close(fig)

# ---------------------------------------------------------------- Pipeline: model actions
fig = plt.figure(figsize=(11, 6.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.axis("off")
ax.text(0.5, 0.965, "What the forecasting pipeline does, step by step", ha="center", fontsize=13, fontweight="bold")


def arrow(x0, y0, x1, y1, c="#555555", ls="-"):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", color=c, lw=1.2, ls=ls))


srcs = ["Accidents (Form 7000-1)\n+ narratives", "Inspections", "Violations", "107(a) orders",
        "Controller/operator\nhistory", "Mines", "Production quarterly\n(hours, employees)"]
ax.text(0.09, 0.90, "1. Public MSHA data", ha="center", fontweight="bold", fontsize=9.5)
for i, s in enumerate(srcs):
    y = 0.80 - i * 0.095
    box(ax, 0.01, y, 0.16, 0.075, "#eeeeee", s, fs=7.5)
    arrow(0.17, y + 0.037, 0.215, 0.5)
ax.text(0.33, 0.90, "2. Build features", ha="center", fontweight="bold", fontsize=9.5)
box(ax, 0.22, 0.68, 0.22, 0.17, "#dfe9f5", "$\\bf{B}$ baseline (67)\nexposure, injury & enforcement\nhistory, ownership changes,\nreport volume", fs=7.8)
box(ax, 0.22, 0.44, 0.22, 0.21, "#fbe8d6", "$\\bf{T}$ text (31), from non-serious\nnarratives only\nS style/specificity lexicon\nE MiniLM embedding drift\nR dispersion, peer distance", fs=7.8)
box(ax, 0.22, 0.30, 0.22, 0.11, "#e3f1e0", "$\\bf{C}$ narrative safety-\nclimate score", fs=7.8)
# timeline
ax.text(0.33, 0.235, "Timing for each origin quarter t", ha="center", fontsize=8, fontweight="bold")
for x0, w, c, t in [(0.22, 0.12, "#c9d9ee", "predictors\nt−7 … t"), (0.34, 0.03, "#dddddd", "gap\nt+1"),
                    (0.37, 0.07, "#f4c7c3", "outcome\nt+2 … t+4")]:
    ax.add_patch(plt.Rectangle((x0, 0.15), w, 0.06, fc=c, ec="#666666", lw=0.6))
    ax.text(x0 + w / 2, 0.18, t, ha="center", va="center", fontsize=6.8)
ax.text(0.33, 0.11, "Outcome: fatality or permanent disability", ha="center", fontsize=7.2, style="italic")
ax.text(0.585, 0.90, "3. One model, many feature sets", ha="center", fontweight="bold", fontsize=9.5)
sets_ = ["B", "B+T", "B+C", "B+C+T", "B+T level only", "B+T without R", "B+T without E", "Borrowed text (controls)"]
for i, s in enumerate(sets_):
    y = 0.80 - i * 0.075
    box(ax, 0.485, y, 0.12, 0.055, "#ffffff" if "borrowed" not in s else "#fde2e0", s, fs=7.3)
    arrow(0.605, y + 0.027, 0.645, 0.5)
for y in (0.765, 0.56, 0.36):
    arrow(0.44, y, 0.483, y)
box(ax, 0.65, 0.40, 0.11, 0.2, "#2a6fbb",
    "", fs=8)
ax.text(0.705, 0.5, "LightGBM\ngradient-boosted\ntrees\n\nhyper-parameters\nchosen on\n2016–2021 folds", ha="center", va="center",
        fontsize=7.6, color="white", fontweight="bold")
ax.text(0.885, 0.90, "4. Predict and evaluate", ha="center", fontweight="bold", fontsize=9.5)
arrow(0.76, 0.5, 0.80, 0.66)
box(ax, 0.80, 0.60, 0.17, 0.14, "#ffffff", "Risk score for every\nmine-quarter in the locked\n2024–2025 holdout\n(5,088 mine-quarters)", fs=7.6)
arrow(0.885, 0.60, 0.885, 0.545)
box(ax, 0.80, 0.40, 0.17, 0.14, "#ffffff", "Compare feature sets:\nΔAUPRC with 95%\nmine-clustered bootstrap CI\n(1,000 draws)", fs=7.6)
arrow(0.885, 0.40, 0.885, 0.345)
box(ax, 0.80, 0.24, 0.17, 0.10, "#ffffff", "Results: Figure 2", fs=7.8)
# side box: LLM substudy
box(ax, 0.50, 0.03, 0.47, 0.14, "#f7f7f7",
    "$\\bf{Side\\ check\\ (not\\ in\\ the\\ forecasting\\ models)}$\n"
    "200 training narratives → qwen3.8:27b, gemma4:31b, gpt-oss:20b (local, Ollama)\n"
    "→ four facts per narrative → agreement and convergent-validity check (Figure 2b)", fs=7.5)
arrow(0.44, 0.52, 0.50, 0.12, c="#999999", ls="--")
pass  # superseded by code/27_figures_polish.py
plt.close(fig)

# ---------------------------------------------------------------- Main paper: polished Figure 1 (quintiles)
c2 = json.loads((R / "study2_confirmation.json").read_text())
q = c2["H2"]["Q_vs_Q1"]
qs = ["Q1", "Q2", "Q3", "Q4", "Q5"]
o = [1.0] + [q[k]["or"] for k in qs[1:]]
lo = [1.0] + [q[k]["ci95"][0] for k in qs[1:]]
hi = [1.0] + [q[k]["ci95"][1] for k in qs[1:]]
fig, ax = plt.subplots(figsize=(6.2, 3.8))
x = np.arange(5)
ax.axhspan(0.3, 1, color=BLUE, alpha=0.06, lw=0)
ax.axhspan(1, 1.3, color=RED, alpha=0.06, lw=0)
ax.axhline(1, color="grey", lw=0.8)
ax.plot(x, o, color=BLUE, lw=1, alpha=0.35, zorder=1)
ax.errorbar(x[1:], o[1:], yerr=[np.array(o[1:]) - lo[1:], np.array(hi[1:]) - o[1:]], fmt="o", color=BLUE, capsize=3, zorder=2)
ax.plot(0, 1, "o", ms=9, mfc="black", mec="black", zorder=3)
ax.text(0, 1.04, "Reference", ha="center", fontsize=8, fontweight="bold")
for k in range(1, 5):
    ax.text(x[k] + 0.08, o[k] - 0.035, f"{(1 - o[k]) * 100:.0f}% lower\nodds vs Q1", fontsize=7.2, va="top", color="#1d4f86")
ax.text(4.45, 1.2, "Higher odds than Q1", ha="right", fontsize=7.5, color=RED)
ax.text(4.45, 0.36, "Lower odds than Q1", ha="right", fontsize=7.5, color=BLUE)
ax.set_xticks(x, ["Q1", "Q2", "Q3", "Q4", "Q5"])
ax.set_xticklabels(["Q1", "Q2", "Q3", "Q4", "Q5"], fontsize=8)
ax.get_xticklabels()[0].set_fontweight("bold")
ax.set_xlabel("Most minor injuries vs expected  ←  fifth of mine-quarters  →  Fewest minor injuries vs expected", fontsize=8)
ax.set_ylabel("Adjusted odds ratio vs Q1 (95% CI)")
ax.set_ylim(0.3, 1.3)
ax.set_xlim(-0.4, 4.85)
fig.tight_layout()
fig.savefig(F / "fig6_quintiles.png", dpi=300)
plt.close(fig)

# ---------------------------------------------------------------- Main paper: polished Figure 3 (forest)
d2 = json.loads((R / "study2_discovery.json").read_text())
c3 = json.loads((R / "study3_confirmation.json").read_text())
d3 = json.loads((R / "study3_discovery.json").read_text())["discovery_train"]
h3 = c3["all_mines_2024_holdout_period"]
m3 = c3["confirmation_mines_train"]


def inv(r):
    return 1 / r["or"], 1 / r["ci95"][1], 1 / r["ci95"][0]


def keep(r):
    return r["or"], r["ci95"][0], r["ci95"][1]


rows = [
    ("Total minor-injury excess\n(exposure, structure, prior serious injury)", [inv(d2["H1"]), inv(c2["H1"]), inv(h3["H8_rdi"])], True),
    ("  + adjusted for enforcement", [inv(d2["H3"]), inv(c2["H3"]), None], False),
    ("  fatalities only", [inv(d2["robustness"]["fatal_outcome"]), inv(c2["robustness"]["fatal_outcome"]), None], False),
    ("Days-away injury excess", [keep(d3["H5"]["X_DA"]), keep(m3["H5"]["X_DA"]), keep(h3["H5"]["X_DA"])], False),
    ("Low-severity injury excess", [keep(d3["H5"]["X_LS"]), keep(m3["H5"]["X_LS"]), keep(h3["H5"]["X_LS"])], False),
    ("No-injury accident excess", [keep(d3["H5"]["X_NI"]), keep(m3["H5"]["X_NI"]), keep(h3["H5"]["X_NI"])], False),
    ("Days-away share (pyramid shape)", [keep(d3["H6"]), keep(m3["H6"]), keep(h3["H6"])], False),
]
sets = [("Discovery", "#999999", "o"), ("Confirmation", BLUE, "s"), ("Later period", ORANGE, "D")]
fig, ax = plt.subplots(figsize=(9.2, 5.2))
fig.subplots_adjust(left=0.30, right=0.66, top=0.92, bottom=0.12)
ax.axvspan(0.6, 1, color=BLUE, alpha=0.06, lw=0)
ax.axvspan(1, 1.7, color=RED, alpha=0.06, lw=0)
ax.axvline(1, color="grey", lw=0.8)
yt, yl = [], []
for i, (lab, vals, head) in enumerate(rows):
    y = len(rows) - i
    yt.append(y)
    yl.append(lab)
    for k, v in enumerate(vals):
        yy = y + (1 - k) * 0.25
        if v is None:
            ax.text(1.72, yy, f"{sets[k][0]}: n/a", fontsize=7, va="center", transform=ax.get_yaxis_transform() if False else ax.transData)
            continue
        ax.errorbar(v[0], yy, xerr=[[v[0] - v[1]], [v[2] - v[0]]], fmt=sets[k][2], color=sets[k][1], ms=4, capsize=2,
                    label=sets[k][0] + " mines" if (i == 0 and k < 2) else ("Later period (2024–25), all mines" if i == 0 else None))
        ax.text(1.72, yy, f"{sets[k][0]}: {v[0]:.2f} ({v[1]:.2f}–{v[2]:.2f})", fontsize=7, va="center",
                fontweight="bold" if head else "normal")
ax.set_xscale("log")
ax.set_xlim(0.6, 1.7)
ax.set_xticks([0.7, 0.8, 1, 1.25, 1.5], ["0.7", "0.8", "1", "1.25", "1.5"])
ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks(yt, yl, fontsize=8)
for t, (_, _, head) in zip(ax.get_yticklabels(), rows):
    if head:
        t.set_fontweight("bold")
ax.set_ylim(0.4, len(rows) + 0.6)
ax.text(0.98, 1.01, "← Lower odds", ha="right", fontsize=7.5, color=BLUE, transform=ax.get_xaxis_transform())
ax.text(1.02, 1.01, "Higher odds →", ha="left", fontsize=7.5, color=RED, transform=ax.get_xaxis_transform())
ax.text(1.72, len(rows) + 0.75, "OR (95% CI)", fontsize=8, fontweight="bold")
ax.set_xlabel("Odds ratio per SD for a serious injury 6–12 months later (95% CI, log scale)")
ax.legend(frameon=False, fontsize=7, loc="lower left", bbox_to_anchor=(0, -0.01))
fig.savefig(F / "fig5_forest.png", dpi=300)
plt.close(fig)
print("ok")
