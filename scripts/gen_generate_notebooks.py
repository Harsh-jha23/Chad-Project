"""Generate one MULTI-TURN generation notebook per model into generation/<model>/.

GPT (codex) + DeepSeek only — haiku benched. Each: load this model's cases slice +
the shared system prompt -> Sample (eyeball conversations) -> Full run (per_case
conversations/case, resumable) -> inspect. Run after gen_cases.py.
"""

import os
import json
from pathlib import Path

ROOT = Path("data/processed/sft_v2_humor/generation")

CLIENT = {
    "gpt": '''import httpx                                  # codex via xypro proxy on :1455
def call_fn(system, user):
    r = httpx.post("http://localhost:1455/v1/chat/completions", timeout=240,
        headers={"Authorization": "Bearer xypro-dev"},
        json={"model": "gpt-5.5", "reasoning_effort": "low",
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]''',

    "deepseek": '''import httpx                                  # deepseek-v4-flash via opencode go (thinking OFF!)
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )
def call_fn(system, user):
    r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=240,
        headers={"Authorization": f"Bearer {DS_KEY}"},
        json={"model": "deepseek-v4-flash", "temperature": 0.85, "max_tokens": 4000,
              "thinking": {"type": "disabled"},
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]''',
}

CONFIG = '''import sys, json
from pathlib import Path
FOLDER = Path.cwd()
ROOT = FOLDER
while not (ROOT / "train_tpu.py").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
import generate_lib as G
GEN = FOLDER.parent
SYSTEM = (GEN / "system_prompt.md").read_text()
CASES = FOLDER / "cases.json"
OUT = FOLDER / "generated.jsonl"
print("folder:", FOLDER.name, "| cases:", len(json.loads(CASES.read_text())))'''

INSPECT = '''recs = [json.loads(l) for l in OUT.open(encoding="utf-8")]
good = [r for r in recs if "conversation" in r]
turns = sum(len(r["conversation"]) // 2 for r in good)
print(f"{len(good)} conversations | ~{turns} turn-pairs | {len({r['topic'] for r in good})} topics")
for r in good[:3]:
    print(f"\\n[{r['category']} / {r['topic']}]")
    for m in r["conversation"]:
        print(f"  {'U   ' if m['role']=='user' else 'chad'}: {m['content']}")'''


def cell(src, md=False):
    return {"cell_type": "markdown" if md else "code", "metadata": {},
            "source": src.splitlines(keepends=True),
            **({} if md else {"execution_count": None, "outputs": []})}


def main():
    for model in ("gpt", "deepseek"):
        cells = [
            cell(f"# Multi-turn generation — `{model}`\n\nTurns this model's slice of `cases.json` into varied "
                 f"**multi-turn** chad conversations via `../system_prompt.md`. **Sample** (3 cases) → **Full run** "
                 f"(per_case conversations/case, resumable) → `generated.jsonl`.\n\n"
                 f"Target ~15k each (both models) = ~30k total.", md=True),
            cell(CONFIG),
            cell(CLIENT[model]),
            cell("# SAMPLE — 3 cases, 3 conversations each. Eyeball the flow, tweak ../system_prompt.md, re-run.\nG.sample(CASES, SYSTEM, call_fn, k=3)"),
            cell("# FULL RUN — 200 conversations/case = ~15k each (30k total across both models). Resumable. Lower workers if rate-limited.\nG.run(CASES, OUT, SYSTEM, call_fn, per_case=200, batch=8, workers=6)"),
            cell(INSPECT),
        ]
        nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
              "nbformat": 4, "nbformat_minor": 5}
        out = ROOT / model / f"generate_{model}.ipynb"
        out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
