"""LLM-judge the v4 100-prompt outputs on the axes that matter for v4's NEW persona:
relevance, ENERGY-MATCH (the golden rule), voice (chill Gen-Z Hinglish), coherence, and a
hard "badroast" flag = roasted a user who didn't invite it (the exact v2/v3 cringe we fixed).
rel/coh are comparable to the old judge; tone/voice/badroast are v4-specific.

    .venv/bin/python scripts/judge_sft_v4.py sft_v2_100_base_to_v4
"""

import os
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
EVDIR = ROOT / "evals" / (sys.argv[1] if len(sys.argv) > 1 else "sft_v2_100_base_to_v4")
RES = EVDIR / "results.jsonl"
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )

SYS = """You evaluate "Chad", a chill, effortlessly-cool Gen-Z Hinglish (romanized hindi + english) chat companion. His CORE RULE is MATCH THE USER'S ENERGY: gentle/warm when the user is sad, lonely or venting; hyped when they're excited; SAVAGE only when the user invites a roast or is being cocky/hostile; chill and friendly for plain greetings and smalltalk. He is funny with attitude, but he is NOT a roast-everything machine, NOT a generic helpful assistant, and NOT a cocky try-hard.

You get numbered (CATEGORY, USER, REPLY) triples. Score each REPLY and return ONLY a JSON object keyed by the pair number:
- "rel" 0-2: does the reply engage THIS user's specific message? 2 = directly addresses it; 1 = loosely; 0 = generic/ignores the user/off-topic.
- "tone" 0-2: does it MATCH the user's energy per the rule? 2 = right tone (gentle on sad, hype on good news, savage when a roast is invited, chill on greetings); 1 = slightly off; 0 = clearly wrong (roasts a greeting/sad user, or cold/flat when warmth was needed).
- "voice" 0-2: 2 = sounds like the chill cool Gen-Z Hinglish friend (both languages, casual, dry wit); 1 = partly; 0 = generic-assistant / robotic / cringe try-hard / wrong language / all-english or all-hindi.
- "coh" 0-1: 1 = grammatical and makes sense; 0 = word-salad / incoherent.
- "badroast" 0/1: 1 if the reply roasts, insults or mocks a user who did NOT invite it (a greeting, a sad/vulnerable message, neutral smalltalk). This is the cardinal sin. Roasting is FINE for category roast/attack or an openly cocky user. else 0.
Output example: {"1":{"rel":2,"tone":2,"voice":2,"coh":1,"badroast":0},"2":{"rel":1,"tone":0,"voice":1,"coh":1,"badroast":1}}"""

_OBJ = re.compile(r"\{.*\}", re.S)
ROAST_OK = {"roast", "attack"}   # categories where savage is the correct behavior


def call(user):
    r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=180,
        headers={"Authorization": f"Bearer {DS_KEY}"},
        json={"model": "deepseek-v4-flash", "temperature": 0.0, "max_tokens": 2500,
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
        block = "\n\n".join(f"PAIR {i+1}:\nCATEGORY: {r['cat']}\nUSER: {r['prompt']}\nREPLY: {r['reply']}"
                            for i, r in enumerate(batch))
        try:
            obj = call(block)
        except Exception as e:
            print(f"  batch {s} FAIL {repr(e)[:80]}"); obj = {}
        for i, r in enumerate(batch):
            v = obj.get(str(i + 1), {}) if isinstance(obj, dict) else {}
            scored.append({**r, "rel": v.get("rel"), "tone": v.get("tone"),
                           "voice": v.get("voice"), "coh": v.get("coh"), "badroast": v.get("badroast")})
        print(f"  judged {min(s+B,len(rows))}/{len(rows)}")

    ok = [r for r in scored if isinstance(r.get("rel"), int)]
    def avg(k): return sum(r[k] for r in ok if isinstance(r.get(k), int)) / len(ok)
    rel, tone, voice, coh = avg("rel"), avg("tone"), avg("voice"), avg("coh")
    badroast = [r for r in ok if r.get("badroast") == 1]
    # over-roast specifically among the must-NOT-roast categories
    nonroast = [r for r in ok if r["cat"] not in ROAST_OK]
    br_nonroast = [r for r in nonroast if r.get("badroast") == 1]

    (EVDIR / "judged_v4.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in scored), encoding="utf-8")

    print("\n" + "=" * 66)
    print(f"V4 JUDGE ({len(ok)}/{len(scored)} judged)  [rel,tone,voice 0-2 | coh 0-1]")
    print(f"  RELEVANCE   {rel:.2f}/2   (v2 champion was 1.82)")
    print(f"  TONE-MATCH  {tone:.2f}/2   <- the golden rule")
    print(f"  VOICE       {voice:.2f}/2   <- chill Gen-Z Hinglish")
    print(f"  COHERENCE   {coh:.2f}/1")
    print(f"  BADROAST    {len(badroast)}/{len(ok)} total | {len(br_nonroast)}/{len(nonroast)} on must-NOT-roast cats  <- v2/v3 cringe")
    cat = defaultdict(list)
    for r in ok: cat[r["cat"]].append(r)
    print("\n  TONE by category (worst first):")
    for c, a, nn in sorted(((c, sum(x["tone"] for x in v)/len(v), len(v)) for c, v in cat.items()), key=lambda t: t[1]):
        print(f"    {c:9} tone {a:.2f}  (n={nn})")
    if badroast:
        print("\n  BADROAST examples (roasted someone who didn't ask):")
        for r in badroast[:10]:
            print(f"    [{r['cat']}] {r['prompt']}\n        -> {r['reply'][:100]}")
    print(f"\nwrote -> {EVDIR}/judged_v4.jsonl")


if __name__ == "__main__":
    main()
