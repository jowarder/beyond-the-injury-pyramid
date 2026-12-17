"""LLM-fact validity substudy (deviation 6): agreement between three local models from three labs on the
same random training reports, and convergent validity of the equipment-identifier fact.

Gwet's AC1 and Cohen's kappa for each binary fact (primary vs each check model; plus Fleiss' kappa across
all three), weighted kappa (quadratic) for the ordinal cause count, prevalence per model, and AUROC-free
convergent validity: share of reports with a coded MSHA equipment model number among reports each model
flags as naming an equipment identifier, versus among those it does not.
Output: results/llm_substudy.json and .md
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402

MODELS = {"qwen3.8:27b": "qwen3.8_27b", "gemma4:31b": "gemma4_31b", "gpt-oss:20b": "gpt-oss_20b"}
BIN = ["uncertainty", "equipment_id", "corrective_action"]


def read(tag):
    p = ROOT / "results" / "llm_raw" / tag / "P0_sub.jsonl"
    if not p.exists():
        return pd.DataFrame()
    rows = [json.loads(l) for l in open(p, encoding="utf-8")]
    return pd.DataFrame([{"row": r["row"], **r["out"]} for r in rows if r["ok"]]).set_index("row"), \
        sum(not r["ok"] for r in rows), len(rows)


def ac1(a, b):
    a, b = np.asarray(a, int), np.asarray(b, int)
    pa = (a == b).mean()
    pi = (a.mean() + b.mean()) / 2
    pe = 2 * pi * (1 - pi)
    return float((pa - pe) / (1 - pe)) if pe < 1 else 1.0


def fleiss(M):
    M = np.asarray(M, int)  # items x raters, binary
    n = M.shape[1]
    k1 = M.sum(1)
    P = (k1 * (k1 - 1) + (n - k1) * (n - k1 - 1)) / (n * (n - 1))
    p1 = k1.sum() / M.size
    Pe = p1 ** 2 + (1 - p1) ** 2
    return float((P.mean() - Pe) / (1 - Pe)) if Pe < 1 else 1.0


def main():
    data, fails = {}, {}
    for name, tag in MODELS.items():
        r = read(tag)
        if isinstance(r, tuple):
            data[name], nfail, ntot = r
            fails[name] = {"attempted": ntot, "invalid_after_retries": nfail}
    common = sorted(set.intersection(*[set(d.index) for d in data.values()]))
    res = {"n_common": len(common), "calls": fails, "prevalence": {}, "pairs": {}, "fleiss_kappa": {}}
    for name, d in data.items():
        dd = d.loc[common]
        res["prevalence"][name] = {f: float(dd[f].mean()) for f in BIN} | {"causes_mean": float(dd["causes"].mean())}
    prim = data["qwen3.8:27b"].loc[common]
    for name in ("gemma4:31b", "gpt-oss:20b"):
        if name not in data:
            continue
        other = data[name].loc[common]
        res["pairs"][name] = {f: {"ac1": ac1(prim[f], other[f]), "kappa": float(cohen_kappa_score(prim[f], other[f])),
                                  "agreement": float((prim[f] == other[f]).mean())} for f in BIN}
        res["pairs"][name]["causes"] = {"weighted_kappa": float(cohen_kappa_score(prim["causes"], other["causes"], weights="quadratic")),
                                        "agreement": float((prim["causes"] == other["causes"]).mean())}
    if len(data) == 3:
        for f in BIN:
            res["fleiss_kappa"][f] = fleiss(np.column_stack([data[m].loc[common, f] for m in MODELS]))
    nar = loader.read_parquet("data/processed/narratives_eligible.parquet", note="13_llm_substudy")
    has_model = nar.loc[common, "EQUIP_MODEL_NO"].astype("string").str.strip().str.strip('"').replace(
        {"": pd.NA, "?": pd.NA, "NA": pd.NA, "UNKNOWN": pd.NA}).notna()
    res["convergent_equipment"] = {}
    for name, d in data.items():
        flag = d.loc[common, "equipment_id"].astype(bool)
        res["convergent_equipment"][name] = {
            "share_with_coded_model_no_if_flagged": float(has_model[flag.values].mean()) if flag.any() else None,
            "share_with_coded_model_no_if_not": float(has_model[~flag.values].mean())}
    (ROOT / "results" / "llm_substudy.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
