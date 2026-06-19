# -*- coding: utf-8 -*-
"""Build 50 focused convo notebooks from scripts/convo_cases.py.

For each category it writes:
    data/aux/convo/<NN-slug>/system_prompt.md   = CONSTITUTION + this category's block + 2 voice examples
    data/aux/convo/<NN-slug>/<slug>.ipynb       = SAMPLE -> FULL RUN -> INSPECT (deepseek engine)

The notebook reads TARGET from env CONVO_TARGET (default 200), so the SAME notebook does an
eyeball (CONVO_TARGET=12) and the full production run (default 200) with no edits.

    .venv/bin/python scripts/build_convo_notebooks.py
"""

import json
from pathlib import Path

from convo_cases import CONSTITUTION, CASES, ANGLES

ROOT = Path("data/aux/convo")

CLIENT = '''import httpx                                  # gpt-5.4-mini via codex proxy :1455, reasoning OFF (none -> no CoT)
def call_fn(system, user):
    r = httpx.post("http://localhost:1455/v1/chat/completions", timeout=180,
        headers={"Authorization": "Bearer xypro-dev"},
        json={"model": "gpt-5.4-mini", "reasoning_effort": "none",
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]'''

USER_BODY = ("different examples for this category now. MAXIMIZE diversity across them: vary the USER "
        "message (phrasing, length, language mix, sub-topic, tone, typos/slang) AND Chad's reply (length, the "
        "hook he throws back, the slang he uses) every single time — never reuse the same opener or the same "
        "closing question twice. Mix the languages: some user msgs lean romanized hindi, some english, some 50-50.")


def system_prompt(name, guidance, examples):
    ex = "\n===\n".join(f"U| {u}\nC| {c}" for u, c in examples)
    return (f"{CONSTITUTION}\n\n"
            f"{'=' * 60}\n"
            f"THIS CATEGORY — {name}\n"
            f"{guidance}\n\n"
            f"Voice examples for THIS category (match this flavour, then generate MANY more, all different):\n"
            f"{ex}\n")


def cells(num, slug, name):
    md = (f"# Convo — {num:02d} {name} (`{slug}`)\n\n"
          f"Focused category. System prompt = this folder's `system_prompt.md`. Writes `generated.jsonl`.\n\n"
          f"Eyeball: `CONVO_TARGET=12`. Full run: default 200. SAMPLE -> FULL RUN -> INSPECT.")
    angles = ANGLES.get(slug, [])
    config = (
        "import os, sys, json\n"
        "from pathlib import Path\n"
        "FOLDER = Path.cwd()\n"
        "ROOT = FOLDER\n"
        "while not (ROOT / 'train_tpu.py').exists() and ROOT != ROOT.parent:\n"
        "    ROOT = ROOT.parent\n"
        "sys.path.insert(0, str(ROOT / 'scripts'))\n"
        "import aux_gen as G\n"
        "SYSTEM = (FOLDER / 'system_prompt.md').read_text()\n"
        "PARSE = G.parse_convo\n"
        "OUT = FOLDER / 'generated.jsonl'\n"
        "TARGET  = int(os.environ.get('CONVO_TARGET', '200'))   # how many to keep\n"
        "BATCH   = int(os.environ.get('CONVO_BATCH', '16'))     # how many to ask per call\n"
        "WORKERS = int(os.environ.get('CONVO_WORKERS', '3'))    # parallel calls\n"
        f'USER = f"Generate {{BATCH}} {USER_BODY}"\n'
        f"ANGLES = {angles!r}\n"
        "print('ready:', FOLDER.name, '| target', TARGET, '| batch', BATCH, '| workers', WORKERS, '|', len(ANGLES), 'angles')")
    sample = ("# SAMPLE — one call, eyeball before the full run.\n"
              "for r in PARSE(call_fn(SYSTEM, USER)):\n    print(G.show(r))")
    full = ("# FULL RUN — generate TARGET examples (resumable; delete generated.jsonl to restart).\n"
            "G.gen(call_fn, SYSTEM, USER, OUT, PARSE, target=TARGET, workers=WORKERS, angles=ANGLES)")
    inspect = ("import json\n"
               "recs = [json.loads(l) for l in OUT.open(encoding='utf-8')]\n"
               "gifs = sum(1 for r in recs if r.get('gif'))\n"
               "print(len(recs), 'examples |', gifs, 'with gif')\n"
               "for r in recs[:12]:\n    print(G.show(r))")

    def c(src, m=False):
        return {"cell_type": "markdown" if m else "code", "metadata": {},
                "source": src.splitlines(keepends=True),
                **({} if m else {"execution_count": None, "outputs": []})}
    return [c(md, True), c(config), c(CLIENT), c(sample), c(full), c(inspect)]


def main():
    for num, slug, name, guidance, examples in CASES:
        d = ROOT / f"{num:02d}-{slug}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "system_prompt.md").write_text(system_prompt(name, guidance, examples), encoding="utf-8")
        nb = {"cells": cells(num, slug, name),
              "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
              "nbformat": 4, "nbformat_minor": 5}
        (d / f"{slug}.ipynb").write_text(json.dumps(nb, indent=1), encoding="utf-8")
        print(f"  {d}/{slug}.ipynb")
    print(f"\nbuilt {len(CASES)} convo notebooks under {ROOT}")


if __name__ == "__main__":
    main()
