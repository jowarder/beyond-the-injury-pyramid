"""Figure S-X and tables for the FRA cross-domain replication. Mirrors Figure 4 / Section S11 of the MSHA paper.
usage: python make_outputs.py WORKDIR OUTDIR"""
import sys, json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
W, O = sys.argv[1], sys.argv[2]
bt = json.load(open(f"{W}/bt_results.json")); pc = json.load(open(f"{W}/pc_results.json")); to = json.load(open(f"{W}/textonly_results.json"))
GREY, BLUE, ORANGE = "#b8b8b8", "#5b7fa8", "#c4520e"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.3))
s, c, own = np.array(bt["strict_keys"]["deltas"]), np.array(bt["coarse_keys"]["deltas"]), bt["own_delta"]
bins = np.linspace(min(s.min(), c.min(), own) - .001, max(s.max(), c.max()) + .001, 40)
a.hist(c, bins, color=GREY, alpha=.8, label=f"Borrowed text, class × state × quarter ({len(c)} draws)")
a.hist(s, bins, color=BLUE, alpha=.75, label=f"Borrowed text, strict matching ({len(s)} draws)")
a.axvline(0, color="k", lw=.8); a.axvline(own, color=ORANGE, lw=2, label=f"Own text, Δ = {own:+.4f}")
a.set_xlabel("Δ AUPRC vs structured baseline (FRA test origins 2021–2025)"); a.set_ylabel("Draws")
a.set_ylim(0, a.get_ylim()[1]*1.45); a.set_title("A. Repeated borrowed-text draws (FRA rail accidents)", loc="left"); a.legend(fontsize=8, frameon=True, framealpha=1, edgecolor="white", loc="upper left")
L = pc["levels"]; ks = sorted(L, key=float)
x = np.array([L[k]["share_reports_injected"]*100 for k in ks]); yo = np.array([L[k]["point"] for k in ks])
lo = np.array([L[k]["ci95"][0] for k in ks]); hi = np.array([L[k]["ci95"][1] for k in ks]); yd = np.array([L[k]["donor_delta_mean"] for k in ks])
b.axhline(0, color="k", lw=.8); b.axhline(own, color="grey", ls=":", lw=1, label="Own text, no injection")
b.plot(x, yd, "s--", color=BLUE, lw=2, ms=7, label="Borrowed text (mean of 10 draws)")
b.errorbar(x, yo, yerr=[yo-lo, hi-yo], fmt="o-", color=ORANGE, lw=2, ms=7, capsize=4, label="Own (injected) text, unit-clustered 95% CI")
b.set_xscale("log"); b.set_xlabel("Share of narratives with injected phrase (%)"); b.set_ylabel("Δ AUPRC vs baseline")
b.set_title("B. Positive control: synthetic phrase", loc="left"); b.legend(fontsize=8, frameon=False, loc="upper left")
fig.tight_layout(); fig.savefig(f"{O}/figS_cross_domain_FRA_borrowed_text.png", dpi=200); fig.savefig(f"{O}/figS_cross_domain_FRA_borrowed_text.pdf")
f = lambda v: f"{v:+.4f}"
rows = ["| Scheme | Draws | Mean Δ AUPRC | 2.5–97.5% of draws | Draws ≥ own Δ |", "|---|---|---|---|---|"]
for n, lab in (("strict_keys", "Strict matching"), ("coarse_keys", "Class × state × quarter, self-matches excluded")):
    r = bt[n]; rows.append(f"| {lab} | {len(r['deltas'])} | {f(r['mean'])} | {f(r['q025'])} to {f(r['q975'])} | {r['share_draws_ge_own']*100:.1f}% |")
t = bt["testtime_swap_strict"]; rows.append(f"| Test-time swap only (own-text model, strict donors at test) | {len(s)} | {f(t['mean'])} | {f(t['q025'])} to {f(t['q975'])} | — |")
pcr = ["| Reports injected | " + " | ".join(f"{L[k]['share_reports_injected']*100:.2f}%" for k in ks) + " |", "|---" * (len(ks)+1) + "|",
       "| Own-text Δ AUPRC (95% CI) | " + " | ".join(f"{L[k]['point']:+.3f} ({L[k]['ci95'][0]:+.3f} to {L[k]['ci95'][1]:+.3f})" for k in ks) + " |",
       "| p (one-sided) | " + " | ".join(f"{L[k]['p_one_sided_le0']:.3f}" for k in ks) + " |",
       "| Borrowed-text Δ (mean of 10) | " + " | ".join(f"{L[k]['donor_delta_mean']:+.4f}" for k in ks) + " |"]
open(f"{O}/tables_cross_domain.md", "w").write("## Table S-X1. Borrowed-text draws (FRA)\n\n" + "\n".join(rows) + "\n\n## Table S-X2. Positive control (FRA)\n\n" + "\n".join(pcr) + "\n")
print("\n".join(rows)); print("\n".join(pcr))
