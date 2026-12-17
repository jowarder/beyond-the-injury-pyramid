"""Tables (markdown + csv) and figure from issue4_run.py output.
Usage: python issue4_report.py RESULTS_DIR LABELS_JSON
LABELS_JSON: ordered {score_column: display label}.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

d = Path(sys.argv[1])
labels = json.loads(Path(sys.argv[2]).read_text())
R = json.loads((d / "issue4_results.json").read_text())
POPS = {"FULL": "Full eligible population", "NARR": "Narrative-eligible subset"}
DES = {"overlapping": "All 6 adjacent origins (overlapping windows)", "nonoverlap_mean": "Non-overlapping (mean of 3 phase designs)"}


def f(x, nd=3):
    return "n/a" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def ci(m, nd=3):
    if m is None:
        return "n/a"
    return f"{f(m['est'], nd)} ({f(m['lo'], nd)}–{f(m['hi'], nd)})"


md = []
for pop, pl in POPS.items():
    if pop not in R:
        continue
    P = R[pop]
    md.append(f"\n## {pl}\n")
    md.append(f"Adjacent-origin design: {P['n_rows']:,} mine-quarters, {P['n_pos']} positive, {P['n_mines']:,} mines. "
              "Phase designs: " + "; ".join(f"{k} {v['n_rows']:,} rows / {v['n_pos']} positive"
                                            for k, v in P["designs"].items() if k.startswith("P")) + ".\n")
    for dn, dl in DES.items():
        md.append(f"\n### Table 2{'a' if dn == 'overlapping' else 'b'} ({pl}): {dl}. Estimate (mine-clustered 95% CI)\n")
        md.append("| Ranking | AUROC | AUPRC | Top-1% lift | Top-1% recall | Top-5% lift | Top-5% recall | Cal. slope | O/E |")
        md.append("|---|---|---|---|---|---|---|---|---|")
        for col, lab in labels.items():
            if col not in P["rungs"]:
                continue
            r = P["rungs"][col]["rank"][dn]
            cal = P["rungs"][col].get("calibration", {}).get(dn)
            md.append(f"| {lab} | {ci(r['auroc'])} | {ci(r['auprc'])} | {ci(r['top1_lift'], 1)} | {ci(r['top1_recall'], 2)} | "
                      f"{ci(r['top5_lift'], 1)} | {ci(r['top5_recall'], 2)} | {ci(cal['cal_slope'], 2) if cal else 'n/a'} | "
                      f"{ci(cal['oe_ratio'], 2) if cal else 'n/a'} |")
    md.append(f"\n### Table 2c ({pl}): unique-event view of the top-1% and top-5% flag lists\n")
    md.append("Counts are exact for the adjacent-origin design and for each phase design; the non-overlapping column "
              "is the mean of the three phases. Recall CIs are mine-clustered.\n")
    md.append("| Ranking | Design | Unique incidents | k | Rows flagged | Positive rows flagged | Distinct mines flagged | "
              "Mines flagged with ≥1 positive | Unique incidents captured | Unique-incident recall (95% CI) |")
    md.append("|---|---|---|---|---|---|---|---|---|---|")
    for col, lab in labels.items():
        if col not in P["rungs"] or col == "random":
            continue
        rr = P["rungs"][col]
        for dn in ["overlapping", "nonoverlap_mean"]:
            if dn == "overlapping":
                c = rr["unique_counts"]["overlapping"]
            else:
                ph = [rr["unique_counts"][p] for p in ("P1", "P2", "P3")]
                c = {k: float(np.mean([x[k] for x in ph])) for k in ph[0]}
            for k in ("top1", "top5"):
                nd = 0 if dn == "overlapping" else 1
                md.append(f"| {lab} | {'adjacent' if dn == 'overlapping' else 'non-overlap'} | {f(c['unique_incidents'], nd)} | {k[3:]}% | "
                          f"{f(c[k + '_rows_flagged'], nd)} | {f(c[k + '_positive_rows_flagged'], nd)} | {f(c[k + '_distinct_mines_flagged'], nd)} | "
                          f"{f(c[k + '_distinct_pos_mines_flagged'], nd)} | {f(c[k + '_unique_incidents_captured'], nd)} | "
                          f"{ci(rr['unique'][dn][k + '_unique_incident_recall'], 2)} |")
(d / "issue4_tables.md").write_text("\n".join(md))

# ---- per-phase sensitivity table
rows = []
for pop in R:
    for col, lab in labels.items():
        if col not in R[pop]["rungs"]:
            continue
        for dn, v in R[pop]["rungs"][col]["rank"].items():
            rows.append({"population": pop, "ranking": lab, "design": dn,
                         **{k: v[k]["est"] for k in v}, **{k + "_lo": v[k]["lo"] for k in v}, **{k + "_hi": v[k]["hi"] for k in v}})
pd.DataFrame(rows).to_csv(d / "issue4_all_designs.csv", index=False)

# ---- figure: AUPRC and top-5% lift, adjacent vs non-overlapping, per population
BLUE, ORANGE = "#257de0", "#f47230"
TXT, TXT2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": TXT, "axes.labelcolor": TXT,
                     "xtick.color": TXT2, "ytick.color": TXT})
pops = [p for p in POPS if p in R]
fig, axes = plt.subplots(len(pops), 2, figsize=(10, 2.0 + 0.45 * len(labels) * len(pops)), squeeze=False)
for i, pop in enumerate(pops):
    cols = [c for c in labels if c in R[pop]["rungs"]]
    y = np.arange(len(cols))[::-1]
    for j, (met, title) in enumerate([("auprc", "AUPRC"), ("top5_lift", "Top-5% lift")]):
        ax = axes[i][j]
        for off, dn, colr, lab in [(0.17, "overlapping", BLUE, "All adjacent origins"),
                                    (-0.17, "nonoverlap_mean", ORANGE, "Non-overlapping windows")]:
            est = np.array([R[pop]["rungs"][c]["rank"][dn][met]["est"] for c in cols])
            lo = np.array([R[pop]["rungs"][c]["rank"][dn][met]["lo"] for c in cols])
            hi = np.array([R[pop]["rungs"][c]["rank"][dn][met]["hi"] for c in cols])
            ax.hlines(y + off, lo, hi, color=colr, lw=2)
            ax.plot(est, y + off, "o", ms=6, color=colr, mec="white", mew=1.5, label=lab, zorder=3)
        if met == "auprc":
            prev = R[pop]["n_pos"] / R[pop]["n_rows"]
            ax.axvline(prev, color=TXT2, lw=1, ls=":")
            ax.text(prev, len(cols) - 0.4, " prevalence", color=TXT2, fontsize=8, va="bottom")
        else:
            ax.axvline(1, color=TXT2, lw=1, ls=":")
        ax.set_yticks(y)
        ax.set_yticklabels([labels[c] for c in cols] if j == 0 else [])
        ax.set_ylim(-0.6, len(cols) - 0.1)
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
        ax.tick_params(axis="y", length=0)
        ax.set_title(f"{POPS[pop]} ({R[pop]['n_pos']} positive / {R[pop]['n_rows']:,})\n{title}" if j == 0 else f"\n{title}",
                     loc="left", fontsize=9.5, color=TXT)
h, l = axes[0][0].get_legend_handles_labels()
fig.legend(h, l, loc="upper right", ncol=2, frameon=False, fontsize=8.5)
fig.text(0.01, 0.005, "Points: estimate; bars: 95% CI from 1,000 mine-clustered bootstrap resamples. Non-overlapping = mean over three "
         "phase-offset designs with origins 3 quarters apart.", fontsize=7.5, color=TXT2)
fig.tight_layout(rect=(0, 0.02, 1, 0.975))
fig.savefig(d / "fig_issue4_windows_ci.png", dpi=200)
print("ok")
