"""After the unlock: add holdout-period narratives to the per-report feature files without recomputing
the training rows (which must be unchanged and come first).

Run after `python code/02_build_panel.py --with-holdout`:
  1. checks the first N rows of the new narratives_eligible.parquet equal the frozen training narratives
  2. rule primitives + MinHash for the new rows (03), appended
  3. all-MiniLM-L6-v2 embeddings for the new rows (05), appended
Then run 06, 06b and 05c on the full files, and 10_analysis.py holdout.
"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / "models" / "hf"))
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402

D = ROOT / "data" / "processed"


def mod(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "code" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    old = loader.read_parquet(D / "narratives_train_frozen.parquet", note="11_holdout_features")
    new = loader.read_parquet(D / "narratives_eligible.parquet", note="11_holdout_features")
    n0 = len(old)
    assert (new["text"].iloc[:n0].to_numpy() == old["text"].to_numpy()).all(), "training rows changed"
    add = new.iloc[n0:]
    print("new holdout-period narratives:", len(add))
    rp = mod("rp", "03_rule_primitives.py")
    prim, mh, _ = rp.run(add.reset_index(drop=True), n_process=4)
    P = pd.concat([loader.read_parquet(D / "doc_rules.parquet", note="11"), prim], ignore_index=True)
    P.to_parquet(D / "doc_rules.parquet", index=False)
    M = np.concatenate([np.load(D / "doc_minhash.npy"), mh])
    np.save(D / "doc_minhash.npy", M)
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    e = m.encode(add["text"].astype(str).tolist(), batch_size=256, normalize_embeddings=True,
                 convert_to_numpy=True).astype(np.float16)
    E = np.concatenate([np.load(D / "emb_minilm.npy"), e])
    np.save(D / "emb_minilm.npy", E)
    assert len(P) == len(M) == len(E) == len(new)
    print("appended; total reports", len(new))


if __name__ == "__main__":
    main()
