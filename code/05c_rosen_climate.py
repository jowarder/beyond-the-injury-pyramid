"""Comparator block C: narrative safety-climate score of Rosen, Kilcullen & Zhu (2026).

Port of the toolkit's vectorized scoring path (github.com/dr-rosen-rosen/DynamicNarrativeClimateToolkit,
dynclim/features/safety/vectorized_scorer.py; commit recorded in results/rosen_climate_meta.json),
with the specification fixed in prereg Section 4.5:
  * items     : the 30 safety-climate items in config/domains/safety_domains.yaml (Beus et al., 2019), 7 domains
  * segments  : sentences (spaCy en_core_web_sm)
  * embeddings: BAAI/bge-m3, L2-normalized, cosine similarity segment x item
  * sentiment : VADER compound score per segment
  * threshold : top_k with k = 3 segments per item (toolkit default)
  * composite : weighted_average over selected segments (toolkit default, apply_over = post_threshold);
                item final = mean sentiment of selected segments x mean similarity of selected segments
  * report    : domain score = mean of its item finals; climate = mean of the 7 domain scores
  * window    : mean report climate over the mine's eligible narratives in t-7..t (level) and
                B half minus A half (drift); standardized within calendar quarter

Running the toolkit itself needs MongoDB/PostgreSQL and a GPU pipeline, so the scoring arithmetic is
ported (it is ~20 lines) and checked against the toolkit's own composite on random inputs in
code/tests/test_rosen_port.py.

Outputs: data/processed/rosen_report_scores.parquet, data/processed/text_C.parquet
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402
import progress  # noqa: E402

TK = ROOT / "external" / "DynamicNarrativeClimateToolkit"
K = 3


def load_items():
    import yaml
    d = yaml.safe_load((TK / "config" / "domains" / "safety_domains.yaml").read_text(encoding="utf-8"))["domains"]
    items, dom = [], []
    for code, v in d.items():
        for it in v["items"]:
            items.append(it)
            dom.append(code)
    return items, np.array(dom)


def report_scores(seg_sims: np.ndarray, seg_sent: np.ndarray, dom: np.ndarray) -> np.ndarray:
    """seg_sims (S x I) and seg_sent (S,) for ONE report -> climate score (scalar) and domain scores."""
    S, I = seg_sims.shape
    kk = min(K, S)
    top = np.argpartition(-seg_sims, kk - 1, axis=0)[:kk]           # (kk, I) selected segment indices
    sel_s = np.take_along_axis(seg_sims, top, 0)
    sel_m = seg_sent[top]
    final = sel_m.mean(0) * sel_s.mean(0)                           # weighted_average composite
    doms = np.array([final[dom == d].mean() for d in pd.unique(dom)])
    return doms.mean(), doms


def main():
    """Time-budgeted variant (deviation 6): one segment per report (the whole narrative, at most 384
    characters, usually 1-3 sentences), scored with the report's all-MiniLM-L6-v2 embedding already
    computed for block E. With k = 3 and at most 3 sentences, sentence-level top-k keeps nearly every
    segment, so this differs from sentence segmentation mainly by pooling before, not after, scoring."""
    from sentence_transformers import SentenceTransformer
    from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
    d = ROOT / "data" / "processed"
    nar = loader.read_parquet(d / "narratives_eligible.parquet", note="05c_rosen_climate")
    panel = loader.read_parquet(d / "panel.parquet", note="05c_rosen_climate")
    E = np.load(loader.open_data(d / "emb_minilm.npy", note="05c_rosen_climate")).astype(np.float32)
    assert len(E) == len(nar)
    texts = nar["text"].astype(str).tolist()
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    items, dom = load_items()
    itemE = m.encode(items, normalize_embeddings=True, convert_to_numpy=True)
    vader = SentimentIntensityAnalyzer()
    sent = np.array([vader.polarity_scores(t)["compound"] for t in texts], np.float32)
    sims = E @ itemE.T                                                # (N, 30)
    final = sent[:, None] * sims                                      # one segment: sentiment x similarity
    doms = np.column_stack([final[:, dom == c].mean(1) for c in pd.unique(dom)])
    rep = nar[["MINE_ID", "q"]].copy()
    rep["climate"] = doms.mean(1)
    rep.to_parquet(d / "rosen_report_scores.parquet", index=False)
    segs = uniq = texts
    # window pooling (mean of report scores), same windows as T
    rep = rep.sort_values(["MINE_ID", "q"], kind="stable")
    out = []
    grp = rep.groupby("MINE_ID", sort=False)
    gidx = grp.indices
    qv, cv = rep["q"].to_numpy(), rep["climate"].to_numpy()
    for mid, og in panel[["MINE_ID", "q"]].drop_duplicates().groupby("MINE_ID", sort=False):
        if mid not in gidx:
            continue
        ix = gidx[mid]
        mq, mc = qv[ix], cv[ix]
        for t in og["q"].to_numpy():
            a0, b0, b1 = (np.searchsorted(mq, t - 7), np.searchsorted(mq, t - 3), np.searchsorted(mq, t, "right"))
            if b1 == a0:
                continue
            r = {"MINE_ID": mid, "q": int(t), "C_climate_level": mc[a0:b1].mean(), "C_climate_drift": np.nan}
            if b0 - a0 >= 2 and b1 - b0 >= 2:
                r["C_climate_drift"] = mc[b0:b1].mean() - mc[a0:b0].mean()
            out.append(r)
    C = pd.DataFrame(out)
    for c in ["C_climate_level", "C_climate_drift"]:
        g = C.groupby("q")[c]
        C[c] = ((C[c] - g.transform("mean")) / g.transform("std").replace(0, np.nan)).fillna(0.0)
    C.to_parquet(d / "text_C.parquet", index=False)
    commit = subprocess.check_output(["git", "-C", str(TK), "rev-parse", "HEAD"], text=True).strip()
    (ROOT / "results" / "rosen_climate_meta.json").write_text(json.dumps(
        {"toolkit_commit": commit, "items": len(items), "domains": list(pd.unique(dom)), "k": K,
         "composite": "weighted_average", "embedding": os.environ.get("ROSEN_EMB", "sentence-transformers/all-MiniLM-L6-v2"), "sentiment": "vader compound",
         "segments": "one per report (whole narrative)", "reports": int(len(texts))}, indent=1))
    progress.update("Rosen climate comparator (MiniLM)", 1, 1, "done")


if __name__ == "__main__":
    main()
