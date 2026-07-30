"""Blind pairwise A/B: base->v2 vs v1->v2 on the same 102 prompts (same seeds).
Position-randomized to kill order bias; DeepSeek picks the better chad reply
(relevance + funny + punchy) or tie. Also prints absolute judged aggregates + length.

    .venv/bin/python scripts/compare_v2_ab.py
"""
import os
import json, re
from pathlib import Path
import httpx

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "evals" / "sft_v2_100"             # base->v2 (original run)
V1V2 = ROOT / "evals" / "sft_v2_100_v1_to_v2"
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )

def load(d):
    return {json.loads(l)["i"]: json.loads(l) for l in (d / "results.jsonl").open(encoding="utf-8") if l.strip()}

def jload(d):
    rows = [json.loads(l) for l in (d / "judged.jsonl").open(encoding="utf-8") if l.strip()]
    ok = [r for r in rows if isinstance(r.get("rel"), int)]
    wl = [len(r["reply"].split()) for r in rows]
    return (sum(r["rel"] for r in ok)/len(ok), sum(r["per"] for r in ok)/len(ok),
            sum(r["coh"] for r in ok)/len(ok), sum(wl)/len(wl))

SYS = """You compare two replies (A and B) from a savage Hinglish roast chatbot to the SAME user message.
Pick the one that is the BETTER chatbot reply overall: more relevant to what the user said, funnier, and punchier (a one-liner that lands beats a long generic rant).
Return ONLY JSON keyed by pair number with "A", "B", or "tie": {"1":"A","2":"tie",...}"""

_OBJ = re.compile(r"\{.*\}", re.S)
def call(u):
    r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=180,
        headers={"Authorization": f"Bearer {DS_KEY}"},
        json={"model": "deepseek-v4-flash", "temperature": 0.0, "max_tokens": 1500, "thinking": {"type": "disabled"},
              "messages": [{"role": "system", "content": SYS}, {"role": "user", "content": u}]})
    r.raise_for_status()
    m = _OBJ.search(r.json()["choices"][0]["message"]["content"])
    return json.loads(m.group(0)) if m else {}

def main():
    base, v1v2 = load(BASE), load(V1V2)
    ids = sorted(set(base) & set(v1v2))
    wins = {"base": 0, "v1v2": 0, "tie": 0}
    B = 10
    for s in range(0, len(ids), B):
        chunk = ids[s:s+B]
        lines, mapping = [], {}
        for n, i in enumerate(chunk, 1):
            swap = (i % 2 == 1)                              # alternate position to cancel order bias
            A, Bn = (v1v2, base) if swap else (base, v1v2)
            mapping[n] = ("v1v2", "base") if swap else ("base", "v1v2")
            lines.append(f'PAIR {n}:\nUSER: {base[i]["prompt"]}\nA: {A[i]["reply"]}\nB: {Bn[i]["reply"]}')
        try:
            obj = call("\n\n".join(lines))
        except Exception as e:
            print("batch fail", repr(e)[:80]); obj = {}
        for n, i in enumerate(chunk, 1):
            pick = str(obj.get(str(n), "tie")).strip().upper()
            if pick == "A": wins[mapping[n][0]] += 1
            elif pick == "B": wins[mapping[n][1]] += 1
            else: wins["tie"] += 1
        print(f"  judged {min(s+B,len(ids))}/{len(ids)}")

    br, bp, bc, bl = jload(BASE)
    vr, vp, vc, vl = jload(V1V2)
    n = len(ids)
    print("\n" + "=" * 60)
    print("ABSOLUTE (separate judge passes — take with salt):")
    print(f"            relevance  persona  coher  avg_words")
    print(f"  base->v2    {br:.2f}      {bp:.2f}     {bc:.2f}    {bl:.1f}")
    print(f"  v1->v2      {vr:.2f}      {vp:.2f}     {vc:.2f}    {vl:.1f}")
    print(f"\nBLIND PAIRWISE A/B (the trustworthy number), n={n}:")
    print(f"  base->v2 wins : {wins['base']:>3}  ({100*wins['base']/n:.0f}%)")
    print(f"  v1->v2   wins : {wins['v1v2']:>3}  ({100*wins['v1v2']/n:.0f}%)")
    print(f"  tie          : {wins['tie']:>3}  ({100*wins['tie']/n:.0f}%)")

if __name__ == "__main__":
    main()
