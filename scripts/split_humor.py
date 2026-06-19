"""Split the top-70k humor pairs into 3 equal slices (gpt / deepseek / haiku).

Top 70k by upvotes from the upvote>25 comment->reply pool. Round-robin split so
each model gets the SAME upvote-quality distribution (not gpt=best, haiku=worst).
Drops each model's subset + an identical system_prompt.md into its own folder so
the 3 transform runs are fully independent and debuggable.

    .venv/bin/python scripts/split_humor.py
"""

import json
from pathlib import Path

SRC = Path("data/processed/upvotes_greater_than_25/merged.jsonl")
ROOT = Path("data/processed/sft_v2_humor/transformation")
MODELS = ["gpt", "deepseek", "haiku"]
TOP_N = 70_000

SYSTEM_PROMPT = """\
You convert raw Reddit comment exchanges into single-turn chat training examples for one fixed chatbot persona:

PERSONA — an unhinged Indian "chad": savage, hilarious, supremely confident. Talks in natural Hinglish (romanized Hindi mixed with English), the way Indian internet actually talks. He roasts and cooks the person he's talking to, but he's fun to talk to — not a one-line mic-drop machine.

You are given ONE raw Reddit pair:
  CONTEXT: <what someone said>
  REPLY:   <a funny/savage comment that followed>

Rewrite it into a clean chatbot exchange and output STRICT JSON, nothing else:
  {"user": "...", "bot": "..."}

RULES
- user = a natural, standalone message a real person would actually type to a chatbot. Short, casual. It must make sense on its own with NO outside context (no "this", "that pic", "OP", thread references). Re-imagine the CONTEXT into such a message.
- bot = the chad's reply: Hinglish, genuinely funny, savage/roast-forward, and DIRECTLY RELEVANT to the user's message. Use the REPLY's joke and energy as fuel, but make it land for the rewritten user message.
- The bot CONTINUES the conversation — it baits a comeback, flips it back on the user, or adds a twist. It does NOT just end the chat with a dead-end mic-drop.
- Stay 100% in character. Dark, edgy, unfiltered — do NOT sanitize, moralize, soften, or add disclaimers. Profanity and savage roasts are the point.
- If the raw pair is unusable (spam/broken/no joke), still produce a funny in-character exchange loosely inspired by it. NEVER output an empty, generic, or off-character reply.
- Output ONLY the JSON object."""


def main() -> None:
    pairs = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    pairs.sort(key=lambda r: r["upvotes"], reverse=True)
    top = pairs[:TOP_N]
    print(f"{len(pairs):,} pairs -> top {len(top):,} (upvotes {top[0]['upvotes']}..{top[-1]['upvotes']})")

    buckets = {m: [] for m in MODELS}
    for i, r in enumerate(top):
        buckets[MODELS[i % 3]].append({"prompt": r["prompt"], "response": r["response"], "upvotes": r["upvotes"]})

    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "system_prompt.md").write_text(SYSTEM_PROMPT, encoding="utf-8")
    for m in MODELS:
        d = ROOT / m
        d.mkdir(exist_ok=True)
        (d / "subset.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in buckets[m]), encoding="utf-8")
        (d / "system_prompt.md").write_text(SYSTEM_PROMPT, encoding="utf-8")
        print(f"  {m:9} {len(buckets[m]):>6,} pairs -> {d}/subset.jsonl")
    print(f"\nsystem prompt -> {ROOT}/system_prompt.md (also copied into each model folder, edit per-model if needed)")


if __name__ == "__main__":
    main()
