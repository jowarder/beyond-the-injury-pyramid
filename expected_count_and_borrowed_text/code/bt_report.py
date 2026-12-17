import json, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score as ap
OUT = "/mnt/project-files/revision_v5/expected_count_and_borrowed_text/"
d = json.load(open("bt_results.json")); aB = d["auprc_B"]; own = d["auprc_own"] - aB
y = np.load("y_te.npy"); m = np.load("mines_te.npy", allow_pickle=True).astype(str); pt = np.load("pred_own.npy"); P = np.load("pred_strict_keys.npy")
rng = np.random.default_rng(7); um, inv = np.unique(m, return_inverse=True); groups = [np.flatnonzero(inv==k) for k in range(len(um))]
sub = P[rng.choice(len(P), 50, replace=False)]; diffs = []
for _ in range(300):
    idx = np.concatenate([groups[k] for k in rng.integers(0, len(um), len(um))])
    diffs.append(ap(y[idx], pt[idx]) - np.mean([ap(y[idx], s[idx]) for s in sub]))
summ = {"auprc_B": aB, "own_delta": own, "seed_sd_own": float(np.std(d["seed_auprc_own"])), "seed_sd_B": float(np.std(d["seed_auprc_B"])),
        "seed_mean_delta": float(np.mean(d["seed_auprc_own"]) - np.mean(d["seed_auprc_B"])),
        "own_minus_donor_clustered": {"point": float(own - (np.mean(d["strict_keys"]["auprc"]) - aB)), "ci95": [float(np.quantile(diffs,.025)), float(np.quantile(diffs,.975))]}}
for k in ("strict_keys", "orig_keys"):
    a = np.array(d[k]["auprc"]) - aB
    summ[k] = {"n_draws": len(a), "mean": float(a.mean()), "median": float(np.median(a)), "q025": float(np.quantile(a,.025)), "q975": float(np.quantile(a,.975)),
               "share_draws_ge_own": float((a >= own).mean()), "p_own_exceeds_donor": float((np.sum(a >= own)+1)/(len(a)+1)),
               "level_share": d[k]["level_share"], "max_self_share": max(d[k]["self_share"]), "same_quarter": d[k].get("donor_same_quarter_check"),
               "mean_auroc": float(np.mean(d[k]["auroc"]))}
if "testtime_swap_strict" in d:
    a = np.array(d["testtime_swap_strict"]) - aB
    summ["testtime_swap_strict"] = {"mean": float(a.mean()), "q025": float(np.quantile(a,.025)), "q975": float(np.quantile(a,.975)), "own_delta_same_model": own}
pc = json.load(open("pc_results.json")); pcl = json.load(open("pc_results_low.json")) if __import__("os").path.exists("pc_results_low.json") else {"levels": {}}
lv = {**pcl["levels"], **pc["levels"]}; summ["positive_control"] = lv
json.dump(summ, open(OUT+"borrowed_text_results.json","w"), indent=1)
fig, ax = plt.subplots(1, 2, figsize=(12, 4.2))
a1 = np.array(d["strict_keys"]["auprc"]) - aB; a2 = np.array(d["orig_keys"]["auprc"]) - aB
bins = np.linspace(min(a1.min(), a2.min(), own)-0.002, max(a1.max(), a2.max())+0.002, 40)
ax[0].hist(a2, bins, color="#b0b0b0", alpha=0.7, label=f"Borrowed text, state × sector × quarter ({len(a2)} draws)")
ax[0].hist(a1, bins, color="#5b7fa6", alpha=0.7, label=f"Borrowed text, strict matching ({len(a1)} draws)")
ax[0].axvline(own, color="#c55a11", lw=2, label=f"Own text, Δ = {own:+.4f}"); ax[0].axvline(0, color="black", lw=0.7)
ax[0].set_xlabel("Δ AUPRC vs structured baseline (later period, narrative subset)"); ax[0].set_ylabel("Draws")
ax[0].set_title("A. Repeated borrowed-text draws", loc="left", fontsize=10); ax[0].legend(fontsize=7)
ks = sorted(lv, key=float); x = [100*lv[k]["share_docs_injected"] for k in ks]
ax[1].errorbar(x, [lv[k]["delta"] for k in ks], yerr=[[lv[k]["delta"]-lv[k]["ci95"][0] for k in ks],[lv[k]["ci95"][1]-lv[k]["delta"] for k in ks]], fmt="o-", color="#c55a11", capsize=3, label="Own (injected) text")
ax[1].plot(x, [lv[k]["donor_delta_mean"] for k in ks], "s--", color="#5b7fa6", label="Borrowed text (mean of 10 draws)")
ax[1].axhline(own, color="grey", lw=0.8, ls=":", label="Own text, no injection"); ax[1].axhline(0, color="black", lw=0.7)
ax[1].set_xscale("log"); ax[1].set_xlabel("Share of narratives with injected phrase (%)"); ax[1].set_ylabel("Δ AUPRC vs baseline")
ax[1].set_title("B. Positive control: synthetic warning phrase", loc="left", fontsize=10); ax[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(OUT+"figS_borrowed_text_draws_and_positive_control.png", dpi=200)
print(json.dumps({k: v for k, v in summ.items() if k != "positive_control"}, indent=1))
for k in ks: print(k, {kk: lv[k][kk] for kk in ("share_docs_injected","delta","ci95","p_one_sided","donor_delta_mean")})
