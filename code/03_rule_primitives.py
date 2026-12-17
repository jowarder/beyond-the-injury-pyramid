"""Per-narrative primitives for the rule-based text features R1-R10 (prereg Section 4.4, Appendix A).

Each narrative is parsed once with spaCy (version and model recorded in the output metadata). The
window-level features are built later by pooling these counts within a mine-window
(code/05_text_window_features.py), never by averaging per-document ratios.

Output: data/processed/doc_rules.parquet, one row per eligible narrative, plus
        data/processed/doc_minhash.npy (128 MinHash values per narrative, same row order).

Usage: python code/03_rule_primitives.py [--in FILE] [--out-dir DIR] [--n-process 4]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

# ------------------------------------------------------------------ frozen lexicons (Appendix A)
HEDGES = ["may", "might", "possibly", "possible", "apparently", "appears", "appeared", "seems", "seemed",
          "believed", "believes", "unclear", "unknown", "unsure", "not sure", "likely", "unlikely",
          "probably", "perhaps", "suspected", "reportedly", "allegedly", "assumed", "presumably",
          "uncertain", "could have", "may have", "might have"]
ROLE_NOUNS = ["employee", "ee", "emp", "miner", "operator", "foreman", "supervisor", "mechanic",
              "electrician", "helper", "laborer", "driver", "contractor", "worker", "man", "crew",
              "victim", "iw", "injured worker", "he", "she", "they", "i", "we"]
CAUSAL = ["because", "due to", "caused", "causing", "resulted in", "resulting in", "as a result",
          "led to", "therefore", "so that", "since", "owing to"]
NORMALIZATION = ["as usual", "routine", "routinely", "normal", "normally", "typical", "typically",
                 "regular", "regularly", "standard procedure", "as always", "everyday", "every day",
                 "usual"]
EQUIP_CS = [r"\b[A-Z]{1,4}-?\d{2,6}[A-Z]?\b"]                       # case-sensitive
EQUIP_CI = [r"#\s?\d+", r"\bunit\s?\d+", r"\bs/n\b|\bserial\b", r"\bmodel\s?[A-Z0-9-]+"]  # case-insensitive


def _dedupe(lists):
    """Words in more than one list are kept in the first list only (Appendix A)."""
    seen, out = set(), []
    for lst in lists:
        keep = [w for w in lst if w not in seen]
        seen.update(keep)
        out.append(keep)
    return out


HEDGES, ROLE_NOUNS, CAUSAL, NORMALIZATION = _dedupe([HEDGES, ROLE_NOUNS, CAUSAL, NORMALIZATION])


def lexicon_regex(words):
    """Longest phrase first, so 'may have' is one match, not 'may' + 'may have'."""
    alts = sorted(words, key=len, reverse=True)
    return re.compile(r"\b(?:" + "|".join(re.escape(w).replace(r"\ ", r"\s+") for w in alts) + r")\b",
                      re.IGNORECASE)


RX = {"hedge": lexicon_regex(HEDGES), "causal": lexicon_regex(CAUSAL),
      "normal": lexicon_regex(NORMALIZATION)}
RX_EQ_CS = [re.compile(p) for p in EQUIP_CS]
RX_EQ_CI = [re.compile(p, re.IGNORECASE) for p in EQUIP_CI]
ROLE_SET = {w for w in ROLE_NOUNS if " " not in w}
ENT_TYPES = {"QUANTITY", "CARDINAL", "TIME", "DATE"}


def regex_counts(text: str) -> dict:
    """Lexicon and regex counts (implementation A; V1 compares against an independent implementation)."""
    eq = sum(len(r.findall(text)) for r in RX_EQ_CS) + sum(len(r.findall(text)) for r in RX_EQ_CI)
    return {"n_hedge": len(RX["hedge"].findall(text)), "n_causal": len(RX["causal"].findall(text)),
            "n_normal": len(RX["normal"].findall(text)), "n_equip": eq}


def is_finite(tok) -> bool:
    if tok.pos_ not in ("VERB", "AUX"):
        return False
    if "Fin" in tok.morph.get("VerbForm"):
        return True
    return any(c.dep_ in ("aux", "auxpass") and "Fin" in c.morph.get("VerbForm") for c in tok.children)


def parse_counts(doc) -> dict:
    words = [t for t in doc if not (t.is_punct or t.is_space)]
    clause_heads = [t for t in doc if t.pos_ in ("VERB", "AUX") and
                    (t.dep_ in ("ROOT", "ccomp", "advcl", "relcl", "conj", "csubj") or t.head == t)]
    finite = [t for t in clause_heads if is_finite(t)]
    passive = [t for t in finite if any(c.dep_ in ("nsubjpass", "auxpass") for c in t.children)]
    agency = 0
    for root in (s.root for s in doc.sents):
        subj = [c for c in root.children if c.dep_ == "nsubj"]
        if any(s.lower_ in ROLE_SET or " ".join(w.lower_ for w in s.subtree) in ROLE_NOUNS for s in subj):
            agency = 1
            break
    return {"n_tokens": len(words), "n_num": sum(t.like_num for t in words),
            "n_ent": sum(1 for e in doc.ents if e.label_ in ENT_TYPES),
            "n_finite": len(finite), "n_passive": len(passive), "agency": agency,
            "n_sent": sum(1 for _ in doc.sents)}


def minhash(texts, num_perm=128, k=5, seed=20261208):
    from datasketch import MinHash
    out = np.zeros((len(texts), num_perm), dtype=np.uint64)
    for i, t in enumerate(texts):
        s = re.sub(r"\s+", " ", t.lower()).strip()
        m = MinHash(num_perm=num_perm, seed=seed)
        for j in range(max(1, len(s) - k + 1)):
            m.update(s[j:j + k].encode("utf-8"))
        out[i] = m.hashvalues
    return out


def run(nar: pd.DataFrame, n_process: int = 1, batch_size: int = 256):
    import spacy
    global textstat
    import textstat
    nlp = spacy.load("en_core_web_sm", disable=["lemmatizer"])
    texts = nar["text"].astype(str).tolist()
    rows = []
    for text, doc in zip(texts, nlp.pipe(texts, n_process=n_process, batch_size=batch_size)):
        r = regex_counts(text)
        r.update(parse_counts(doc))
        r["n_chars"] = len(text)
        # Flesch-Kincaid parts, so the pooled grade is exact: 0.39*W/S + 11.8*Syl/W - 15.59
        r["fk_words"] = textstat.lexicon_count(text, removepunct=True)
        r["fk_sents"] = max(1, textstat.sentence_count(text))
        r["fk_syll"] = textstat.syllable_count(text)
        rows.append(r)
    prim = pd.concat([nar.drop(columns=["text"]).reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    meta = {"spacy": spacy.__version__, "textstat": textstat.__version__, "model": "en_core_web_sm",
            "model_version": nlp.meta.get("version"), "minhash": {"num_perm": 128, "char_k": 5,
                                                                  "seed": 20261208}}
    return prim, minhash(texts), meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", type=Path, default=ROOT / "data" / "processed" / "narratives_eligible.parquet")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "processed")
    ap.add_argument("--n-process", type=int, default=4)
    a = ap.parse_args()
    if ROOT in a.inp.resolve().parents:
        import loader
        nar = loader.read_parquet(a.inp, note="03_rule_primitives")
    else:
        nar = pd.read_parquet(a.inp)
    prim, mh, meta = run(nar, a.n_process)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    prim.to_parquet(a.out_dir / "doc_rules.parquet", index=False)
    np.save(a.out_dir / "doc_minhash.npy", mh)
    (a.out_dir / "doc_rules_meta.json").write_text(json.dumps(meta, indent=1))
    print(prim.describe().T.to_string())


if __name__ == "__main__":
    main()
