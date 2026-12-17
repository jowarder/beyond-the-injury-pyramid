"""Sentence embeddings for every eligible narrative (prereg 4.4, E1-E3).

Primary: BAAI/bge-large-en-v1.5. Robustness (V6): Qwen/Qwen3-Embedding-0.6B. Comparator block C
(Rosen et al., 2026) uses BAAI/bge-m3. All run locally on CPU (the GPU is used by the LLM run); model
files are cached inside the paper folder (models/hf, not in git). Vectors are L2-normalized, float16.

Output: data/processed/emb_<short>.npy (rows aligned with narratives_eligible.parquet)
Usage : python code/05_embeddings.py --model BAAI/bge-large-en-v1.5 [--batch 64]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402
import progress  # noqa: E402

SHORT = {"sentence-transformers/all-MiniLM-L6-v2": "minilm", "BAAI/bge-large-en-v1.5": "bge_large", "Qwen/Qwen3-Embedding-0.6B": "qwen3emb06",
         "BAAI/bge-m3": "bge_m3"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="BAAI/bge-large-en-v1.5")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--threads", type=int, default=6)
    a = ap.parse_args()
    import torch
    from sentence_transformers import SentenceTransformer
    torch.set_num_threads(a.threads)
    nar = loader.read_parquet("data/processed/narratives_eligible.parquet", note=f"05_embeddings {a.model}")
    texts = nar["text"].astype(str).tolist()
    m = SentenceTransformer(a.model, device="cpu")
    out = ROOT / "data" / "processed" / f"emb_{SHORT[a.model]}.npy"
    part = out.with_suffix(".partial.npy")
    chunk = 4096
    done = np.load(part) if part.exists() else np.zeros((0, m.get_sentence_embedding_dimension()), np.float16)
    t0, start = time.time(), len(done)
    name = f"Embeddings {SHORT[a.model]}"
    for i in range(start, len(texts), chunk):
        e = m.encode(texts[i:i + chunk], batch_size=a.batch, normalize_embeddings=True,
                     convert_to_numpy=True, show_progress_bar=False).astype(np.float16)
        done = np.concatenate([done, e])
        np.save(part, done)
        progress.update(name, len(done), len(texts), "running", started=t0)
        print(f"{len(done)}/{len(texts)}", flush=True)
    np.save(out, done)
    part.unlink(missing_ok=True)
    progress.update(name, len(done), len(texts), "done")
    meta = {"model": a.model, "dim": int(done.shape[1]), "rows": int(done.shape[0]),
            "sentence_transformers": __import__("sentence_transformers").__version__, "torch": torch.__version__}
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()
