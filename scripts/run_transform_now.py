"""Test each model live + transform 50 examples each -> side-by-side for eyeballing.

Writes per working model: transformed.jsonl + side_by_side.md (raw vs chad).
"""

import os
import json
import subprocess
import sys
from pathlib import Path

import httpx

sys.path.insert(0, "scripts")
import transform_lib as T

ROOT = Path("data/processed/sft_v2_humor/transformation")
SYSTEM = (ROOT / "system_prompt.md").read_text(encoding="utf-8")
N = 50
DS_KEY = os.environ.get("OPENCODE_API_KEY", "")
if not DS_KEY:
    raise SystemExit(
        "OPENCODE_API_KEY is not set. Put it in .env or export it - never hardcode keys."
    )


def codex(system, user):
    r = httpx.post("http://localhost:1455/v1/chat/completions",
        headers={"Authorization": "Bearer xypro-dev"},
        json={"model": "gpt-5.5", "reasoning_effort": "low",
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, timeout=180)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def deepseek(system, user):
    r = httpx.post("https://opencode.ai/zen/go/v1/chat/completions",
        headers={"Authorization": f"Bearer {DS_KEY}"},
        json={"model": "deepseek-v4-flash", "temperature": 0.4, "max_tokens": 4096,
              "thinking": {"type": "disabled"},
              "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}, timeout=120)
    r.raise_for_status()
    return r.json()["choices"][0]["message"]["content"]


def haiku(system, user):
    o = subprocess.run(["claude", "-p", user, "--model", "claude-haiku-4-5", "--append-system-prompt", system],
                       capture_output=True, text=True, timeout=120)
    return o.stdout


CALLS = {"deepseek": deepseek, "gpt": codex, "haiku": haiku}


def run_model(name, call_fn):
    folder = ROOT / name
    pairs = [json.loads(l) for l in (folder / "subset.jsonl").open(encoding="utf-8")][:N]
    # quick health check on 1 real pair
    try:
        probe = T.transform_batch(call_fn, SYSTEM, pairs[:1])[0]
    except Exception as e:
        print(f"  {name:9} CONNECT FAIL: {repr(e)[:120]}")
        return
    if "user" not in probe:
        print(f"  {name:9} BAD OUTPUT (refusal/format): {str(probe)[:140]}")
        return
    print(f"  {name:9} OK (probe: USER={probe['user'][:50]!r})  -> transforming {len(pairs)}...")

    rows = []
    for i in range(0, len(pairs), 5):
        chunk = pairs[i:i + 5]
        rows += list(zip(chunk, T.transform_batch(call_fn, SYSTEM, chunk)))
    good = [r for _, r in rows if "user" in r]
    (folder / "transformed.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for _, r in rows), encoding="utf-8")
    with (folder / "side_by_side.md").open("w", encoding="utf-8") as f:
        f.write(f"# {name} — raw Reddit vs chad ({len(good)}/{len(rows)} ok)\n\n")
        for src, rec in rows:
            f.write(f"### r/{src.get('source','?')}  (upvotes {src.get('upvotes','?')})\n")
            f.write(f"- **RAW CONTEXT:** {src['prompt']}\n- **RAW REPLY:** {src['response']}\n")
            if "user" in rec:
                f.write(f"- **chad USER →** {rec['user']}\n- **chad BOT →** {rec['bot']}\n\n")
            else:
                f.write(f"- **FAILED →** {str(rec)[:160]}\n\n")
    print(f"  {name:9} DONE: {len(good)}/{len(rows)} good -> {folder}/side_by_side.md")


def main():
    only = sys.argv[1:] or ["deepseek", "gpt", "haiku"]
    for name in only:
        run_model(name, CALLS[name])


if __name__ == "__main__":
    main()
