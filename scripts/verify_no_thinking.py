"""Probe GPT-5.5 (xypro :1455) and DeepSeek-v4-flash (opencode zen) with a long
generation prompt and report whether either is emitting reasoning/thinking tokens.

Signals checked, per model:
  * latency (thinking models are markedly slower)
  * usage.completion_tokens_details.reasoning_tokens  (OpenAI-style)
  * any reasoning_tokens anywhere in usage
  * message.reasoning_content / message.reasoning      (DeepSeek/other think fields)
  * the visible content (sanity: did it actually produce convos?)

    .venv/bin/python scripts/verify_no_thinking.py
"""

import os
import json
import time
from pathlib import Path

import httpx

GEN = Path("data/processed/sft_v2_humor/generation")
SYSTEM = (GEN / "system_prompt.md").read_text(encoding="utf-8")
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )

# A long, realistic generation user-turn (mirrors generate_lib.gen_block).
USER = """TOPIC: study motivation
SITUATION: user can't focus on studies and keeps procrastinating, exams are close
STYLE EXAMPLES (voice only — do NOT copy, IGNORE their single-turn format):
{"user": "padhai me mann nahi lagta", "bot": "mann to mera bhi nahi lagta tujhse, phir bhi kar raha hu. ja padh"}
{"user": "gym join karu but motivation nahi aati", "bot": "motivation ka wait? kal subah uth aur ja, soch mat"}

Generate 6 NEW, varied multi-turn conversations for this situation. Use the U| / C| line format,
one message per line, conversations separated by a line of ===."""


def find_reasoning_tokens(usage):
    """Return reasoning_tokens if present anywhere in the usage dict, else None."""
    if not isinstance(usage, dict):
        return None
    hits = {}
    for k, v in usage.items():
        if "reason" in k.lower() and isinstance(v, int):
            hits[k] = v
        if isinstance(v, dict):
            for k2, v2 in v.items():
                if "reason" in k2.lower():
                    hits[f"{k}.{k2}"] = v2
    return hits or None


def probe(name, url, headers, body):
    print("=" * 78)
    print(f"PROBE: {name}  ->  {url}")
    print(f"  request body keys: {list(body.keys())}")
    for hint in ("reasoning_effort", "thinking"):
        if hint in body:
            print(f"  thinking-control sent: {hint} = {body[hint]!r}")
    t0 = time.time()
    try:
        r = httpx.post(url, headers=headers, json=body, timeout=300)
        dt = time.time() - t0
        r.raise_for_status()
    except Exception as e:
        print(f"  FAILED after {time.time()-t0:.1f}s: {repr(e)[:200]}")
        return
    data = r.json()
    msg = data["choices"][0]["message"]
    content = msg.get("content") or ""
    usage = data.get("usage", {})

    print(f"  latency        : {dt:.1f}s")
    print(f"  usage          : {json.dumps(usage)}")
    rt = find_reasoning_tokens(usage)
    print(f"  reasoning_tokens in usage: {rt if rt is not None else 'NONE (good)'}")
    # message-level reasoning fields (DeepSeek puts CoT in reasoning_content)
    reason_field = msg.get("reasoning_content") or msg.get("reasoning")
    if reason_field:
        print(f"  !! message.reasoning_content PRESENT ({len(str(reason_field))} chars) -> THINKING ON")
        print(f"     preview: {str(reason_field)[:160]!r}")
    else:
        print(f"  message reasoning field   : NONE (good)")
    print(f"  message keys   : {list(msg.keys())}")
    print(f"  content length : {len(content)} chars")
    print(f"  --- content (first 600 chars) ---")
    print("  " + content[:600].replace("\n", "\n  "))
    print()


def main():
    # 1) GPT-5.5 via xypro proxy (reasoning_effort=low as the notebooks use)
    probe(
        "GPT-5.5 (reasoning_effort=low)",
        "http://localhost:1455/v1/chat/completions",
        {"Authorization": "Bearer xypro-dev"},
        {"model": "gpt-5.5", "reasoning_effort": "low",
         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]},
    )
    # 2) DeepSeek-v4-flash, thinking disabled (as the notebooks use)
    probe(
        "DeepSeek-v4-flash (thinking disabled)",
        "https://opencode.ai/zen/go/v1/chat/completions",
        {"Authorization": f"Bearer {DS_KEY}"},
        {"model": "deepseek-v4-flash", "temperature": 0.85, "max_tokens": 4000,
         "thinking": {"type": "disabled"},
         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": USER}]},
    )


if __name__ == "__main__":
    main()
