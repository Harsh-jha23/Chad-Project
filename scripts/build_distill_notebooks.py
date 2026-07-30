"""Generate the two distill notebooks into data/distill/<model>/ (gpt + deepseek),
so they can run in PARALLEL on their own subset.jsonl half. Mirrors the v2 transform
notebook layout. Run after build_distill_subset.py.

    .venv/bin/python scripts/build_distill_notebooks.py
"""

import os
import json
from pathlib import Path

ROOT = Path("data/distill")

CLIENT = {
    "gpt": '''import httpx                                  # codex via xypro proxy on :1455 (may 429 on bulk -> lean on deepseek)
def call_fn(system, user):
    r = httpx.post("http://localhost:1455/v1/chat/completions", timeout=180,
        headers={"Authorization": "Bearer xypro-dev"},
        json={"model": "gpt-5.5", "reasoning_effort": "low",
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]''',

    "deepseek": '''import httpx                                  # deepseek-v4-flash via opencode go (thinking OFF) - reliable bulk engine
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )
def call_fn(system, user):
    r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=180,
        headers={"Authorization": f"Bearer {DS_KEY}"},
        json={"model": "deepseek-v4-flash", "temperature": 0.4, "max_tokens": 2500,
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
import distill_lib as D
SYSTEM = (FOLDER.parent / "system_prompt.md").read_text()
SUBSET = FOLDER / "subset.jsonl"
OUT = FOLDER / "distilled.jsonl"
print("folder:", FOLDER.name, "| comments:", sum(1 for _ in SUBSET.open()))'''

INSPECT = '''import json
from collections import Counter
if not OUT.exists():
    print("no distilled.jsonl yet — run the FULL RUN cell above.")
else:
    recs = [json.loads(l) for l in OUT.open(encoding="utf-8")]
    good = [r for r in recs if "q" in r]
    drops = [r for r in recs if "_drop" in r]
    ngif = sum(1 for r in good if r.get("gif"))
    print(f"{len(good):,} KEPT | {len(drops):,} LLM-dropped | {len(recs):,} processed | gif on {ngif}/{len(good)}")
    print("top drop reasons:", Counter(r["_drop"] for r in drops).most_common(10))
    # FULL list of LLM-dropped comments for eyeballing (regex pre-drops are in ../dropped/)
    (FOLDER / "llm_dropped.txt").write_text(
        f"# {len(drops)} comments the LLM dropped during distillation. (regex pre-drops -> ../dropped/)\\n\\n"
        + "\\n".join(f"[{r.get('_drop','?')}] {r.get('src','')}" for r in drops), encoding="utf-8")
    print(f"-> wrote all {len(drops)} LLM-drops to {FOLDER.name}/llm_dropped.txt")
    for r in good[:10]:
        for q in r["q"]:
            print("U:", q)
        print("C:", r["a"] + (f"  <gif>{r['gif']}</gif>" if r.get("gif") else ""))
        print()'''


def cell(src, md=False):
    return {"cell_type": "markdown" if md else "code", "metadata": {},
            "source": src.splitlines(keepends=True),
            **({} if md else {"execution_count": None, "outputs": []})}


def main():
    for model in ("gpt", "deepseek"):
        cells = [
            cell(f"# Distill (backtranslation) — `{model}`\n\nReal Hinglish comments (this model's half of "
                 f"`subset.jsonl`) -> `{{q, a}}` chat pairs via `../system_prompt.md`: the LLM writes a SHORT "
                 f"first-person query, perspective-shifts the response to address the user (no moderation), and "
                 f"DROPS context-dependent ones. Batch-6, id-keyed, resumable.\n\n"
                 f"**Sample** (eyeball 12, tweak `../system_prompt.md`) -> **Full run** -> `distilled.jsonl`. "
                 f"Run the gpt + deepseek notebooks in parallel.", md=True),
            cell(CONFIG),
            cell(CLIENT[model]),
            cell("# SAMPLE — 20 RANDOM comments through THIS model (same pipeline as the full run). Eyeball:\n"
                 "# 3 registers (hindi/english/mix) per query, perspective-shift, drops. Re-run for a fresh 20.\n"
                 "D.sample(SUBSET, SYSTEM, call_fn, n=20)"),
            cell("# FULL RUN — the REAL distill path (batch 6, identical to the mass overpass) -> distilled.jsonl.\n"
                 "# LIMIT = a small number for a quick real-path check; set LIMIT = None for the FULL 40k overpass.\n"
                 "LIMIT = None   # None = full overpass; set a small int for a quick check\n"
                 "D.run(SUBSET, OUT, SYSTEM, call_fn, batch_size=6, workers=6, limit=LIMIT, resume=(LIMIT is None))\n"
                 "print('done -> distilled.jsonl  |  set LIMIT = None and re-run THIS cell for the full overpass')"),
            cell(INSPECT),
        ]
        nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
              "nbformat": 4, "nbformat_minor": 5}
        out = ROOT / model / f"distill_{model}.ipynb"
        out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
