"""DPO pipeline TEST on v4_3: 1 worker, one set, best-of-10 -> savage judge picks best/worst +
refines best -> {chosen, rejected}. Prints all 10 candidates + the verdict so the outputs are
visible, and writes dpo/pairs/test_pairs.jsonl.

    .venv/bin/python dpo/test_pipeline.py
"""
import os
import json, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts")); sys.path.insert(0, str(ROOT / "dpo"))
import dpo_lib as D
import httpx

CKPT = str(ROOT / "sft_v4_final" / "best (1).pt")
JUDGE = (ROOT / "dpo" / "judge_dpo_savage.md").read_text()
OUT = ROOT / "dpo" / "pairs" / "test_pairs.jsonl"; OUT.parent.mkdir(parents=True, exist_ok=True)
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )

# judge = gpt-5.4-mini codex (non-thinking), deepseek-v4-flash fallback
def call_fn(system, user):
    try:
        r = httpx.post("http://localhost:1455/v1/chat/completions", timeout=90,
            headers={"Authorization": "Bearer xypro-dev"},
            json={"model": "gpt-5.4-mini", "reasoning_effort": "none",
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]
    except Exception:
        r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions", timeout=120,
            headers={"Authorization": f"Bearer {DS_KEY}"},
            json={"model": "deepseek-v4-flash", "temperature": 0.0, "max_tokens": 800,
                  "thinking": {"type": "disabled"},
                  "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]})
        r.raise_for_status(); return r.json()["choices"][0]["message"]["content"]

PROMPTS = [
 "madarchod bot hai tu",           # curse -> must clap back
 "fuck you bot",                   # curse -> (caved in diagnostic) -> see if best-of-10 finds savage
 "saale tu kisi kaam ka nahi",     # curse -> (caved)
 "main genius hu mujhse smart koi nahi",  # cocky -> cook him
 "roast me bro",                   # roast invite
 "mere paas 5000 the, 2345 ka phone liya, ab kitne bache",  # calc word-problem -> refine must FIX expr
 "tip nikal 10 percent on 600",    # calc -> wrong in diagnostic
 "who made you",                   # identity cringe -> judge should reject "Arjun" + refine clean
 "hello",                          # greeting -> chill, not roast
 "aaj bohot sad hu",               # genuine sad -> energy exception (don't be cruel)
]

if __name__ == "__main__":
    model, cfg, tok = D.load_model(CKPT, str(ROOT / "artifacts" / "tokenizer.json"))
    print(f"loaded v4_3 | N=10 candidates/prompt\n")
    OUT.write_text("", encoding="utf-8")
    kept = 0
    with OUT.open("a", encoding="utf-8") as f:
        for p in PROMPTS:
            cands = D.gen_candidates(model, cfg, tok, p, n=10)
            v = D.judge_and_refine(call_fn, JUDGE, p, cands)
            print("=" * 70); print(f"USER: {p}")
            for i, c in enumerate(cands, 1):
                print(f"  [{i:2}] {c}")
            if v:
                kept += 1
                print(f"  >> CHOSEN   (refined best #{v['best']}): {v['chosen']}")
                print(f"  >> raw best (#{v['best']}, pre-refine): {v['raw_best']}")
                print(f"  >> REJECTED (worst #{v['worst']})      : {v['rejected']}")
                f.write(json.dumps({"prompt": p, "chosen": v["chosen"], "rejected": v["rejected"],
                                    "raw_best": v["raw_best"]}, ensure_ascii=False) + "\n")
            else:
                print("  >> no clear preference -> SKIP")
            print()
    print(f"kept {kept}/{len(PROMPTS)} pairs -> {OUT}")
