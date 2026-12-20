"""Drive multi-turn chad conversation generation for ONE model until per_case is hit.

Loops generate_lib.run() (resumable) until every topic reaches --per_case, compacting
the output between rounds (drop error/leaked records) so counts stay honest. Call_fns
have retry/backoff for an unattended multi-hour run. A round that makes NO progress
(endpoint down) stops the loop instead of spinning.

    .venv/bin/python scripts/run_generation.py gpt      --per_case 600 --workers 4
    .venv/bin/python scripts/run_generation.py deepseek --per_case 600 --workers 6
"""

from __future__ import annotations

import argparse
import os
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import generate_lib as G

GEN = ROOT / "data/processed/sft_v2_humor/generation"
SYSTEM = (GEN / "system_prompt.md").read_text(encoding="utf-8")
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )


def _retry(fn, tries=4, base=2.0):
    last = None
    for i in range(tries):
        try:
            return fn()
        except Exception as e:                       # transient 429/5xx/connection -> backoff
            last = e
            time.sleep(base * (i + 1))
    raise last


def gpt_call(system, user):
    def go():
        r = httpx.post("http://localhost:1455/v1/chat/completions", timeout=300,
            headers={"Authorization": "Bearer xypro-dev"},
            json={"model": "gpt-5.5", "reasoning_effort": "low",
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    return _retry(go)


def ds_call(system, user):
    def go():
        r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=180,
            headers={"Authorization": f"Bearer {DS_KEY}"},
            json={"model": "deepseek-v4-flash", "temperature": 0.85, "max_tokens": 4000,
                  "thinking": {"type": "disabled"},
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]})
        r.raise_for_status()
        return r.json()["choices"][0]["message"]["content"]
    return _retry(go)


CALLS = {"gpt": gpt_call, "deepseek": ds_call}


def compact(out_path, per_case):
    """Keep only good, non-leaked conversations; rewrite file. Return capped good count."""
    if not out_path.exists():
        return 0
    keep, counts = [], {}
    for l in out_path.open(encoding="utf-8"):
        try:
            r = json.loads(l)
        except Exception:
            continue
        conv = r.get("conversation")
        if not conv:                                         # drop _error / _bad records
            continue
        if any(G._REDDIT.search(m["content"]) for m in conv):  # scrub legacy leaks too
            continue
        keep.append(r)
        t = r.get("topic"); counts[t] = counts.get(t, 0) + 1
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(out_path)
    return sum(min(v, per_case) for v in counts.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", choices=["gpt", "deepseek"])
    ap.add_argument("--engine", choices=["gpt", "deepseek"], default=None,
                    help="which API to call; defaults to <model>. Decouple to e.g. "
                         "generate gpt's cases via deepseek when gpt is rate-limited.")
    ap.add_argument("--per_case", type=int, default=600)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max_rounds", type=int, default=20)
    a = ap.parse_args()

    folder = GEN / a.model
    cases_path = folder / "cases.json"
    out = folder / "generated.jsonl"
    engine = a.engine or a.model
    call = CALLS[engine]
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    target = len(cases) * a.per_case

    def log(m):
        print(f"[{a.model}] {m}", flush=True)

    log(f"START {len(cases)} cases x {a.per_case} = {target} target | batch={a.batch} workers={a.workers}")
    for rnd in range(1, a.max_rounds + 1):
        have = compact(out, a.per_case)
        log(f"round {rnd}: have {have}/{target} good convos")
        if have >= target:
            log("TARGET REACHED")
            break
        G.run(cases_path, out, SYSTEM, call,
              per_case=a.per_case, batch=a.batch, workers=a.workers, log=log)
        after = compact(out, a.per_case)
        log(f"round {rnd} end: {have} -> {after}")
        if after <= have:
            log("NO PROGRESS this round (endpoint likely down) — stopping")
            break
    log(f"FINISHED: {compact(out, a.per_case)}/{target} good conversations")


if __name__ == "__main__":
    main()
