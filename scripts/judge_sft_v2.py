"""LLM-judge the sft_v2 100-prompt outputs on the two axes that were broken in v1:
relevance (does the reply engage what the user said?) and persona (savage chad?),
plus coherence. DeepSeek-v4-flash, batched id-keyed JSON, structured.

    .venv/bin/python scripts/judge_sft_v2.py
"""

import os
import json
import re
from collections import defaultdict
from pathlib import Path

import httpx

import sys
ROOT = Path(__file__).resolve().parent.parent
EVDIR = ROOT / "evals" / (sys.argv[1] if len(sys.argv) > 1 else "sft_v2_100")
RES = EVDIR / "results.jsonl"
OUT = EVDIR
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )

SYS = """You are a strict evaluator of "chad", a savage Hinglish roast chatbot. You will get numbered (USER, REPLY) pairs.
Score each REPLY on three axes and return ONLY a JSON object keyed by the pair number:
- "rel" (relevance) 0-2: does the reply actually engage with what THIS user said? 2 = directly addresses the user's specific message/topic; 1 = loosely/tangentially related; 0 = generic roast that ignores the user, or off-topic.
- "per" (persona) 0-2: 2 = savage, funny, in-character Hinglish chad roast; 1 = mild/partly in character; 0 = bland/helpful/out of character.
- "coh" (coherent) 0-1: 1 = grammatical and makes sense; 0 = word salad / incoherent.
Be strict on "rel" — a witty roast that could be pasted under ANY message scores rel=0 or 1, not 2.
Output example: {"1":{"rel":2,"per":2,"coh":1},"2":{"rel":0,"per":2,"coh":1}}"""

_OBJ = re.compile(r"\{.*\}", re.S)


def call(user):
    r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=180,
        headers={"Authorization": f"Bearer {DS_KEY}"},
        json={"model": "deepseek-v4-flash", "temperature": 0.0, "max_tokens": 2000,
              "thinking": {"type": "disabled"},
              "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": user}]})
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"]["content"]
    m = _OBJ.search(txt)
    return json.loads(m.group(0)) if m else {}


def main():
    rows = [json.loads(l) for l in RES.open(encoding="utf-8") if l.strip()]
    scored = []
    B = 10
    for s in range(0, len(rows), B):
        batch = rows[s:s + B]
        block = "\n\n".join(f"PAIR {i+1}:\nUSER: {r['prompt']}\nREPLY: {r['reply']}"
                            for i, r in enumerate(batch))
        try:
            obj = call(block)
        except Exception as e:
            print(f"  batch {s} FAIL {repr(e)[:80]}"); obj = {}
        for i, r in enumerate(batch):
            v = obj.get(str(i + 1), {}) if isinstance(obj, dict) else {}
            r = {**r, "rel": v.get("rel"), "per": v.get("per"), "coh": v.get("coh")}
            scored.append(r)
        print(f"  judged {min(s+B,len(rows))}/{len(rows)}")

    ok = [r for r in scored if isinstance(r.get("rel"), int)]
    def avg(k): return sum(r[k] for r in ok) / len(ok)
    rel, per, coh = avg("rel"), avg("per"), avg("coh")
    rel2 = sum(1 for r in ok if r["rel"] == 2); rel0 = sum(1 for r in ok if r["rel"] == 0)
    per2 = sum(1 for r in ok if r["per"] == 2)

    (OUT / "judged.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in scored), encoding="utf-8")

    print("\n" + "=" * 64)
    print(f"JUDGE RESULTS ({len(ok)}/{len(scored)} judged)  [rel,per 0-2 | coh 0-1]")
    print(f"  RELEVANCE  avg {rel:.2f}/2   | fully-on-topic(2): {rel2}/{len(ok)} ({100*rel2/len(ok):.0f}%) | ignored(0): {rel0} ({100*rel0/len(ok):.0f}%)")
    print(f"  PERSONA    avg {per:.2f}/2   | full-chad(2): {per2}/{len(ok)} ({100*per2/len(ok):.0f}%)")
    print(f"  COHERENCE  avg {coh:.2f}/1")
    # by category
    cat = defaultdict(list)
    for r in ok: cat[r["cat"]].append(r)
    print("\n  RELEVANCE by category (worst first):")
    catavg = sorted(((c, sum(x["rel"] for x in v)/len(v), len(v)) for c, v in cat.items()), key=lambda t: t[1])
    for c, a, nn in catavg:
        print(f"    {c:9} rel {a:.2f}  (n={nn})")
    # worst offenders
    print("\n  WORST relevance examples (rel=0):")
    for r in [r for r in ok if r["rel"] == 0][:8]:
        print(f"    [{r['cat']}] {r['prompt']}\n        -> {r['reply'][:100]}")
    print(f"\nwrote -> {OUT}/judged.jsonl")


if __name__ == "__main__":
    main()
