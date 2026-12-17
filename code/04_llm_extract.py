"""LLM fact extraction F1-F4 with local Ollama models (prereg Sections 4.4, 4.7; Appendix B).

One call per narrative returns {"causes", "uncertainty", "equipment_id", "corrective_action"}.
Settings: temperature 0, fixed seed 20261208, JSON schema-constrained output, thinking off where the model
allows (gpt-oss cannot turn reasoning off, so it uses the lowest level, "low"). Two retries on invalid
JSON, then the row is recorded as missing.

Output is append-only JSONL, so runs resume after interruption:
  results/llm_raw/<model>/<prompt>.jsonl   one line per narrative: {"row", "out", "ok", "ms", "tries"}

Usage:
  python code/04_llm_extract.py --model qwen3.8:27b --prompt P0 [--rows FILE] [--limit N]
  --rows: a text file of row indices (into narratives_eligible.parquet) to process, e.g. the 2,000-row
          validation sample; default is every eligible narrative.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
import loader  # noqa: E402
import prompts  # noqa: E402
import progress  # noqa: E402

URL = "http://localhost:11434/api/chat"
SEED = 20261208
PROMPTS = {"P0": prompts.PRIMARY, **prompts.PARAPHRASES}


def valid(o) -> bool:
    return (isinstance(o, dict) and set(o) == {"causes", "uncertainty", "equipment_id", "corrective_action"}
            and isinstance(o["causes"], int) and not isinstance(o["causes"], bool) and 0 <= o["causes"] <= 3
            and all(isinstance(o[k], bool) for k in ("uncertainty", "equipment_id", "corrective_action")))


def call(model: str, prompt: str, text: str, timeout=600):
    body = {"model": model, "stream": False, "format": prompts.SCHEMA,
            "messages": [{"role": "user", "content": prompt.format(NARRATIVE=text)}],
            "options": {"temperature": 0, "seed": SEED, "num_ctx": 4096},
            "think": "low" if model.startswith("gpt-oss") else False,
            "keep_alive": "30m"}
    r = requests.post(URL, json=body, timeout=timeout)
    r.raise_for_status()
    return r.json()["message"]["content"]


def extract(model, prompt_id, texts: pd.Series, out: Path, limit=None, log_every=200, workers=4):
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, encoding="utf-8") as f:
            done = {json.loads(l)["row"] for l in f if l.strip()}
    todo = [i for i in texts.index if i not in done][:limit]
    prompt = PROMPTS[prompt_id]
    def one(i):
        rec = {"row": int(i), "ok": False, "out": None, "tries": 0}
        s = time.time()
        for tries in range(1, 4):
            rec["tries"] = tries
            try:
                o = json.loads(call(model, prompt, texts[i]))
                if valid(o):
                    rec.update(ok=True, out=o)
                    break
                rec["out"] = o
            except json.JSONDecodeError as e:
                rec["err"] = str(e)[:200]
            except requests.RequestException as e:  # server restarting: wait, then retry
                rec["err"] = str(e)[:200]
                time.sleep(20)
        rec["ms"] = int(1000 * (time.time() - s))
        return rec

    t0, n = time.time(), 0
    with open(out, "a", encoding="utf-8") as f, ThreadPoolExecutor(workers) as ex:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            if n % 5 == 0 or n == len(todo):
                progress.update(f"LLM {model} {prompt_id}{out.stem[len(prompt_id):]}", n, len(todo),
                                "done" if n == len(todo) else "running", started=t0)
            if n % log_every == 0:
                rate = n / (time.time() - t0)
                print(f"{model} {prompt_id}: {n}/{len(todo)}  {rate:.2f}/s  eta {(len(todo) - n) / rate / 3600:.1f} h",
                      flush=True)
    return n, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt", default="P0", choices=list(PROMPTS))
    ap.add_argument("--rows", type=Path)
    ap.add_argument("--texts", type=Path, help="parquet with columns row, text (edited texts for V4)")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--since", type=int, default=None, help="only narratives dated in or after this year")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--tag", default="", help="suffix for the output file, e.g. run2 for the determinism check")
    a = ap.parse_args()
    if a.texts:
        ed = loader.read_parquet(a.texts, note=f"04_llm_extract {a.model}")
        nar = ed.set_index("row")
    else:
        nar = loader.read_parquet("data/processed/narratives_eligible.parquet", note=f"04_llm_extract {a.model}")
    texts = nar["text"].astype(str)
    if a.since:
        texts = texts[pd.to_datetime(nar["date"]).dt.year >= a.since]
    if a.rows:
        texts = texts.loc[[int(x) for x in a.rows.read_text().split()]]
    out = ROOT / "results" / "llm_raw" / a.model.replace(":", "_") / f"{a.prompt}{a.tag}.jsonl"
    n, secs = extract(a.model, a.prompt, texts, out, a.limit, workers=a.workers)
    print(f"done {n} in {secs / 60:.1f} min -> {out}")


if __name__ == "__main__":
    main()
