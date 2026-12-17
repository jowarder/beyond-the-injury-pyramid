"""Final figures (17 Dec 2026): main-paper Figure 2 (Study 4 forest) and Figure 3 (benchmark AUPRC).
Redraws from the same result files used for the final figures; nothing is refitted or recomputed.
  Figure 2 <- results/study4_discovery.json, results/study4_confirmation.json   (as code/27_figures_polish.py)
  Figure 3 <- forecasting_benchmarks/results/res_{orig,strict}.json, untouched/untouched_results.json (as forecasting_benchmarks/code/make_outputs.py)
Usage: python code/28_figures_final.py <study4_dir> <critical_fixes_dir> <out_dir>
"""
import json, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D

S4, CF, OUT = (Path(p) for p in sys.argv[1:4])
OUT.mkdir(parents=True, exist_ok=True)

# ---- shared system -------------------------------------------------------------
INK, INK2, INK3, RULE, GRID = "#191919", "#5c5c5c", "#8a8a8a", "#bdbdbd", "#ececec"
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"   # validated reference slots 1,2 + neutral
plt.rcParams.update({
    "font.family": ["Inter", "DejaVu Sans"], "font.size": 8.5,
    "axes.edgecolor": RULE, "axes.linewidth": 0.8, "axes.labelcolor": INK, "axes.labelsize": 8.5,
    "xtick.color": INK2, "ytick.color": INK, "xtick.labelsize": 8, "ytick.labelsize": 8.5,
    "xtick.major.size": 3, "xtick.major.width": 0.8, "ytick.major.size": 0,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600, "savefig.bbox": "tight", "savefig.pad_inches": 0.06,
    "pdf.fonttype": 42, "legend.frameon": False,
})

def save(fig, stem):
    fig.savefig(OUT / f"{stem}.png")
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)

# =============================================================================== Figure 2
d4 = json.loads((S4 / "study4_discovery.json").read_text())["discovery_train"]
c4 = json.loads((S4 / "study4_confirmation.json").read_text())
SETS = [d4, c4["confirmation_mines_train"], c4["all_mines_2024_holdout_period"]]
ROWS = [("No-injury accidents", "no exposure terms", "H11a_NI_no_exposure", False),
        ("No-injury accidents", "with exposure terms", "H11b_NI_with_exposure", False),
        ("Minor injuries", "no exposure terms", "MI_no_exposure_descriptive", False),
        ("Minor injuries", "with exposure terms", "H11c_MI_with_exposure", True),
        ("Detected reporting noncompliance", "30 CFR 50.20 citation", "H9", False)]
STY = [("Discovery mines", "#8a8a8a", "o", 4.6), ("Confirmation mines", BLUE, "s", 4.4),
       ("Later period (2024–25), all mines", ORANGE, "D", 4.2)]
OFF = [0.24, 0, -0.24]
fmt = lambda v: f"{v[0]:.2f} ({v[1]:.2f}–{v[2]:.2f})"

fig = plt.figure(figsize=(7.2, 4.6))
ax = fig.add_axes([0.30, 0.13, 0.44, 0.76])
XL = (0.55, 2.8)
n = len(ROWS)
ax.axvline(1, color=INK3, lw=0.8, zorder=1)
for i, (lab, sub, key, head) in enumerate(ROWS):
    y = n - i
    if head:  # quiet band marks the primary test, instead of colouring the whole plane
        ax.axhspan(y - 0.46, y + 0.46, color="#f3f3f3", lw=0, zorder=0)
    if i:
        ax.axhline(y + 0.5, color=GRID, lw=0.8, zorder=0)
    for k, s in enumerate(SETS):
        r = s[key]; v = (r["or"], r["ci95"][0], r["ci95"][1]); yy = y + OFF[k]
        name, col, mk, ms = STY[k]
        ax.plot([v[1], v[2]], [yy, yy], color=col, lw=1.6, solid_capstyle="round", zorder=2)
        if k == 0:  # hollow: keeps Discovery apart from Later period in grayscale print
            ax.plot(v[0], yy, mk, mfc="white", mec=col, ms=ms, mew=1.3, zorder=3)
        else:
            ax.plot(v[0], yy, mk, color=col, ms=ms, mec="white", mew=0.9, zorder=3)
        ax.text(1.03, yy, fmt(v), transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=7.6, color=INK, fontweight="semibold" if head else "normal")
    ax.text(-0.03, y + 0.07, lab, transform=ax.get_yaxis_transform(), ha="right", va="bottom",
            fontsize=8.5, color=INK, fontweight="semibold" if head else "normal")
    ax.text(-0.03, y + 0.01, sub, transform=ax.get_yaxis_transform(), ha="right", va="top",
            fontsize=7.6, color=INK2, fontweight="semibold" if head else "normal")
ax.set_xscale("log"); ax.set_xlim(*XL)
ax.set_xticks([0.6, 0.8, 1, 1.5, 2, 2.5], ["0.6", "0.8", "1", "1.5", "2", "2.5"])
ax.xaxis.set_minor_locator(mt.NullLocator())
ax.set_yticks([]); ax.spines["left"].set_visible(False)
ax.set_ylim(0.45, n + 0.5)
ax.grid(axis="x", color=GRID, lw=0.7, zorder=0); ax.set_axisbelow(True)
ax.text(1.03, n + 0.68, "OR (95% CI)", transform=ax.get_yaxis_transform(), fontsize=8, color=INK,
        fontweight="semibold", va="bottom")
ax.annotate("", xy=(0.80, 1.035), xytext=(0.96, 1.035), xycoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="-|>", color=INK3, lw=0.7, mutation_scale=7))
ax.annotate("", xy=(1.25, 1.035), xytext=(1.04, 1.035), xycoords=("data", "axes fraction"),
            arrowprops=dict(arrowstyle="-|>", color=INK3, lw=0.7, mutation_scale=7))
ax.text(0.79, 1.035, "lower odds", transform=ax.get_xaxis_transform(), ha="right", va="center", fontsize=7.3, color=INK2)
ax.text(1.27, 1.035, "higher odds", transform=ax.get_xaxis_transform(), ha="left", va="center", fontsize=7.3, color=INK2)
ax.set_xlabel("Odds ratio for a serious injury 6–12 months later (log scale)\n"
              "per SD of log count, or cited vs not cited", labelpad=6, fontsize=8.2, color=INK, linespacing=1.4)
h = [Line2D([0], [0], color=c, lw=1.6, marker=m, ms=s, mfc="white" if i == 0 else c, mec=c if i == 0 else "white",
             mew=1.3 if i == 0 else 0.9) for i, (_, c, m, s) in enumerate(STY)]
fig.legend(h, [s[0] for s in STY], loc="upper left", bbox_to_anchor=(0.02, 1.02), ncol=3,
           fontsize=7.8, handlelength=1.8, columnspacing=1.6, handletextpad=0.5, labelcolor=INK)
save(fig, "Figure2_study4_counts")

# =============================================================================== Figure 3
R = {v: json.loads((CF / "results" / f"res_{v}.json").read_text()) for v in ("orig", "strict")}
U = json.loads((CF / "untouched" / "untouched_results.json").read_text())
ORDER = ["Random", "Hours worked", "Minor-injury count", "Exposure-adjusted excess", "Prior serious injuries",
         "Logistic, 6 count terms", "Logistic, full B", "LightGBM B", "LightGBM B+T"]
PANELS = [("FULL", "Full eligible population", "42,687 mine-quarters, 0.81% positive", 0.20),
          ("NARR", "Narrative subset (≥3 reports)", "5,088 mine-quarters, 3.7% positive", 0.32),
          ("UNT", "Untouched check (outcomes 2026)", "7,132 mine-quarters, 0.77% positive", 0.32)]
VERS = [("orig", BLUE, "o", "2026 snapshot features"), ("strict", ORANGE, "D", "Point-in-time features")]
get = lambda pn, ver: U[ver] if pn == "UNT" else R[ver][pn]

fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.6), sharey=True,
                        gridspec_kw=dict(wspace=0.16))
fig.subplots_adjust(left=0.2, right=0.985, top=0.80, bottom=0.14)
for pi, (ax, (pn, title, sub, xmax)) in enumerate(zip(axs, PANELS)):
    ax.axhline(3.5, color=RULE, lw=0.7, zorder=1)  # below: fitted models; above: single-signal rankings
    pv = get(pn, "strict")["prevalence"]
    ax.axvline(pv, color=INK3, lw=0.9, ls=(0, (3, 2)), zorder=1)
    ax.text(pv + 0.004, len(ORDER) - 0.45, "prevalence", fontsize=6.8, color=INK2, va="center", ha="left")
    for j, (ver, col, mk, _) in enumerate(VERS):
        r = get(pn, ver)
        for m in ORDER:
            if m not in r["point"]:
                continue
            y = len(ORDER) - 1 - ORDER.index(m) + (0.16 if j == 0 else -0.16)
            v = r["point"][m]["auprc"]; lo, hi = r["ci95"][m]["auprc"]
            ax.plot([lo, hi], [y, y], color=col, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(v, y, mk, color=col, ms=4.6 if mk == "o" else 4.0, mec="white", mew=0.9, zorder=3)
    ax.set_xlim(0, xmax)
    ax.xaxis.set_major_locator(mt.MultipleLocator(0.1)); ax.xaxis.set_minor_locator(mt.MultipleLocator(0.05))
    ax.tick_params(axis="x", which="minor", length=2, color=RULE)
    ax.xaxis.set_major_formatter(mt.FuncFormatter(lambda x, _: "0" if x == 0 else f"{x:.1f}"))
    ax.grid(axis="x", which="both", color=GRID, lw=0.7, zorder=0); ax.set_axisbelow(True)
    ax.text(0, 1.115, title, transform=ax.transAxes, fontsize=8, color=INK, fontweight="semibold", va="bottom")
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
    if pi:
        ax.spines["left"].set_visible(False)
axs[0].set_yticks(range(len(ORDER)), ORDER[::-1])
axs[0].set_ylim(-0.6, len(ORDER) - 0.25)
fig.supxlabel("AUPRC (95% mine-clustered CI)", fontsize=8.5, color=INK, y=0.015)
h = [Line2D([0], [0], color=c, lw=1.6, marker=m, ms=4.4, mec="white", mew=0.9) for _, c, m, _ in VERS]
fig.legend(h, [v[3] for v in VERS], loc="upper left", bbox_to_anchor=(0.005, 0.995), ncol=2, fontsize=7.8,
           handlelength=1.8, columnspacing=1.6, handletextpad=0.5, labelcolor=INK)
save(fig, "Figure3_benchmarks_auprc")
print("ok")
