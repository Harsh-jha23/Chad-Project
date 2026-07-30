"""Generate one transform notebook per model into transformation/<model>/.

Clients use raw httpx (codex + deepseek, both OpenAI-compatible) and `claude -p`
(haiku) — matches what's actually installed/working. Run after split_humor.py.
"""

import os
import json
from pathlib import Path

ROOT = Path("data/processed/sft_v2_humor/transformation")

CLIENT = {
    "gpt": '''import httpx                                  # codex via xypro proxy on :1455
def call_fn(system, user):
    r = httpx.post("http://localhost:1455/v1/chat/completions", timeout=180,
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
    r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=120,
        headers={"Authorization": f"Bearer {DS_KEY}"},
        json={"model": "deepseek-v4-flash", "temperature": 0.4, "max_tokens": 4096,
              "thinking": {"type": "disabled"},          # <- the ONE flag that disables deepseek thinking
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]''',

    "haiku": '''import subprocess                            # haiku via your Claude Code subscription ($0 but SLOW ~9min/50)
def call_fn(system, user):                       # system goes in --append-system-prompt (else Claude refuses as "injection")
    o = subprocess.run(["claude", "-p", user, "--model", "claude-haiku-4-5", "--append-system-prompt", system],
                       capture_output=True, text=True, timeout=180)
    return o.stdout
# NOTE: too slow for the full 23k slice — use deepseek/codex for bulk, haiku only for a small quality check.''',
}

CONFIG = '''import sys, json
from pathlib import Path
FOLDER = Path.cwd()
ROOT = FOLDER
while not (ROOT / "train_tpu.py").exists() and ROOT != ROOT.parent:
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "scripts"))
import transform_lib as T
SYSTEM = (FOLDER / "system_prompt.md").read_text()
SUBSET = FOLDER / "subset.jsonl"
OUT = FOLDER / "transformed.jsonl"
print("folder:", FOLDER.name, "| pairs:", sum(1 for _ in SUBSET.open()))'''

INSPECT = '''recs = [json.loads(l) for l in OUT.open(encoding="utf-8")]
good = [r for r in recs if "user" in r]
print(f"{len(good)}/{len(recs)} good")
for r in good[:8]:
    print("\\nUSER:", r["user"]); print("BOT :", r["bot"])'''


def cell(src, md=False):
    return {"cell_type": "markdown" if md else "code", "metadata": {},
            "source": src.splitlines(keepends=True),
            **({} if md else {"execution_count": None, "outputs": []})}


def main():
    for model in ("gpt", "deepseek", "haiku"):
        cells = [
            cell(f"# Transform — `{model}`\n\nRewrites this slice of the top-70k Reddit pairs into `{{user, bot}}` "
                 f"chat examples (chad persona) via `system_prompt.md`. Batch-5, id-keyed, resumable.\n\n"
                 f"**Sample** (eyeball the voice, tweak the prompt) → **Full run**. Output: `transformed.jsonl`.", md=True),
            cell(CONFIG),
            cell(CLIENT[model]),
            cell("# SAMPLE — eyeball 10, then tweak system_prompt.md\nT.sample(SUBSET, SYSTEM, call_fn, n=10)"),
            cell("# FULL RUN — resumable. deepseek/codex: workers=6. haiku: keep workers=2 (it's slow).\nT.run(SUBSET, OUT, SYSTEM, call_fn, batch_size=5, workers=6)"),
            cell(INSPECT),
        ]
        nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
              "nbformat": 4, "nbformat_minor": 5}
        out = ROOT / model / f"transform_{model}.ipynb"
        out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"  wrote {out}")


if __name__ == "__main__":
    main()
