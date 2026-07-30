"""Build 4 SIMPLE aux notebooks into data/aux/ : {convo,calc} x {gpt,deepseek}.
One simple prompt each (data/aux/<task>_system.md), engine split like the distill.

    .venv/bin/python scripts/build_aux_notebooks.py
"""

import os
import json
from pathlib import Path

ROOT = Path("data/aux")
TARGET = 10   # small for eyeballing; bump to ~1000 per engine for the real run

CLIENT = {
    "gpt": '''import httpx                                  # gpt-5.5 via xypro proxy :1455
def call_fn(system, user):
    r = httpx.post("http://localhost:1455/v1/chat/completions", timeout=180,
        headers={"Authorization": "Bearer xypro-dev"},
        json={"model": "gpt-5.5", "reasoning_effort": "low",
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]''',
    "deepseek": '''import httpx                                  # deepseek-v4-flash, thinking off
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )
def call_fn(system, user):
    r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=180,
        headers={"Authorization": f"Bearer {DS_KEY}"},
        json={"model": "deepseek-v4-flash", "temperature": 0.8, "max_tokens": 2500,
              "thinking": {"type": "disabled"},
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]''',
}


def cells(task, engine):
    config = (f"import sys, json\nfrom pathlib import Path\n"
              f"FOLDER = Path.cwd()\nROOT = FOLDER\n"
              f"while not (ROOT / 'train_tpu.py').exists() and ROOT != ROOT.parent:\n    ROOT = ROOT.parent\n"
              f"sys.path.insert(0, str(ROOT / 'scripts'))\nimport aux_gen as G\n"
              f"SYSTEM = (FOLDER.parent / 'system_prompt.md').read_text()\n"
              f"PARSE = G.parse_{task}\nOUT = FOLDER / 'generated.jsonl'\n"
              f"TARGET = {TARGET}\nUSER = 'Generate 12 examples now, all different.'\n"
              f"print('ready:', OUT, '| target', TARGET)")
    sample = ("# SAMPLE — one call, eyeball before the full run.\n"
              "for r in PARSE(call_fn(SYSTEM, USER))[:8]:\n    print(G.show(r))")
    full = ("# FULL RUN — generate TARGET examples (resumable). Other engine runs in parallel.\n"
            "G.gen(call_fn, SYSTEM, USER, OUT, PARSE, target=TARGET, workers=2)")
    inspect = ("import json\nrecs = [json.loads(l) for l in OUT.open(encoding='utf-8')]\n"
               "print(len(recs), 'examples')\nfor r in recs[:10]:\n    print(G.show(r))")
    md = f"# Aux — {task} ({engine})\n\nSimple one-prompt generation via `../system_prompt.md`. Writes `generated.jsonl`. Run the {engine} + other-engine notebooks in parallel.\n\nSAMPLE → FULL RUN → INSPECT."

    def c(src, m=False):
        return {"cell_type": "markdown" if m else "code", "metadata": {},
                "source": src.splitlines(keepends=True),
                **({} if m else {"execution_count": None, "outputs": []})}
    return [c(md, True), c(config), c(CLIENT[engine]), c(sample), c(full), c(inspect)]


def main():
    for task in ("convo", "calc"):
        for engine in ("gpt", "deepseek"):
            d = ROOT / task / engine
            d.mkdir(parents=True, exist_ok=True)
            nb = {"cells": cells(task, engine),
                  "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
                  "nbformat": 4, "nbformat_minor": 5}
            (d / f"{task}_{engine}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
            print(f"  wrote {d}/{task}_{engine}.ipynb")


if __name__ == "__main__":
    main()
