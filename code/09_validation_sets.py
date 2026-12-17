"""Build the measurement-check sets (prereg 5.6), training-period narratives only.

V2/V3 sample: 2,000 narratives dated 2012+ (deviation 4), stratified by year x coal/metal x degree group,
seed 20261208 -> results/validation/sample_rows.txt

V4 metamorphic set: for each fact, 200 sample narratives where the primary model's answer allows the edit to
flip it; one scripted sentence is appended. Needs the primary P0 outputs for the sample.
-> data/processed/metamorphic.parquet (row id >= 10,000,000 to keep it apart; base row and edit recorded)
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402

SEED = 20261208
OUT = ROOT / "results" / "validation"
EDITS = {
    "corrective_action": ("The area was barricaded and the crew was retrained on the task procedure.",
                          lambda o: not o["corrective_action"]),
    "equipment_id": ("The haul truck involved was unit #4512.", lambda o: not o["equipment_id"]),
    "uncertainty": ("It is unclear exactly how the injury occurred.", lambda o: not o["uncertainty"]),
    "causes": ("Poor lighting in the work area also contributed.", lambda o: o["causes"] <= 1),
}


def sample():
    nar = loader.read_parquet("data/processed/narratives_eligible.parquet", note="09_validation_sets")
    nar["year"] = pd.to_datetime(nar["date"]).dt.year
    nar = nar[(nar["year"] >= 2012) & (nar["year"] <= 2023)]
    nar["dg"] = nar["deg"].map(lambda d: {"00": "00", "03": "0304", "04": "0304", "05": "0506", "06": "0506"}.get(d, "10"))
    nar["stratum"] = nar["year"].astype(str) + nar["COAL_METAL_IND"].astype(str) + nar["dg"]
    rng = np.random.default_rng(SEED)
    w = nar.groupby("stratum")["text"].transform("size")
    # proportional allocation with at least one per stratum
    idx = nar.groupby("stratum", group_keys=False).apply(
        lambda g: g.sample(max(1, round(2000 * len(g) / len(nar))), random_state=int(rng.integers(1e9))))
    idx = idx.sample(min(2000, len(idx)), random_state=SEED).index.sort_values()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "sample_rows.txt").write_text(" ".join(map(str, idx)))
    print("sample", len(idx))
    return idx


def metamorphic():
    nar = loader.read_parquet("data/processed/narratives_eligible.parquet", note="09_validation_sets")
    rows = [int(x) for x in (OUT / "sample_rows.txt").read_text().split()]
    p0 = {}
    with open(ROOT / "results" / "llm_raw" / "qwen3.8_27b" / "P0.jsonl", encoding="utf-8") as f:
        for l in f:
            r = json.loads(l)
            if r["ok"]:
                p0[r["row"]] = r["out"]
    rng = np.random.default_rng(SEED)
    recs, k = [], 10_000_000
    for fact, (sent, ok) in EDITS.items():
        cand = [r for r in rows if r in p0 and ok(p0[r])]
        for r in rng.choice(cand, min(200, len(cand)), replace=False):
            text = nar.at[int(r), "text"].rstrip()
            sep = "" if text.endswith(".") else "."
            recs.append({"row": k, "base_row": int(r), "fact": fact, "text": f"{text}{sep} {sent}"})
            k += 1
    df = pd.DataFrame(recs)
    df.to_parquet(ROOT / "data" / "processed" / "metamorphic.parquet", index=False)
    print(df["fact"].value_counts().to_dict())


if __name__ == "__main__":
    {"sample": sample, "metamorphic": metamorphic}[sys.argv[1]]()
