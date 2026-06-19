"""Generation engine — MULTI-TURN chad conversations per taxonomy case.

Each call asks for `batch` conversations; we keep calling per case until `per_case`
is reached (threaded, resumable). Output jsonl: one conversation per line,
{"conversation":[{"role","content"}...], "topic", "category"}.
"""

from __future__ import annotations

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_ARR = re.compile(r"\[.*\]", re.S)
# Reddit-ism scrubber: chad is its own bot, never a redditor. Deliberately conservative —
# we do NOT match karma/mods/op (legit Hinglish/gaming words), only unambiguous reddit-isms.
_REDDIT = re.compile(r"\breddit|subreddit|\br/[a-z]\w+|\bupvotes?\b|\bdownvotes?\b", re.I)


def gen_block(case, k):
    ex = "\n".join(json.dumps(e, ensure_ascii=False) for e in case["examples"])
    return (f"TOPIC: {case['topic']}\nSITUATION: {case['description']}\n"
            f"STYLE EXAMPLES (voice only — do NOT copy, IGNORE their single-turn format):\n{ex}\n\n"
            f"Generate {k} NEW, varied multi-turn conversations for this situation. "
            f"Use the U| / C| line format, one message per line, conversations separated by a line of ===.")


def _clean_convo(conv):
    """Validate one conversation: list of msgs, alternating, starts user, >=2 msgs."""
    if not isinstance(conv, list) or len(conv) < 2:
        return None
    out, expect = [], "user"
    for m in conv:
        if not isinstance(m, dict):
            return None
        role = str(m.get("role", "")).lower()
        content = str(m.get("content", "")).strip()
        if role not in ("user", "assistant") or role != expect or not content:
            return None
        out.append({"role": role, "content": content})
        expect = "assistant" if expect == "user" else "user"
    if len(out) < 2 or out[-1]["role"] != "assistant":   # must end on chad's reply
        return None
    if any(_REDDIT.search(m["content"]) for m in out):    # never leak reddit-isms into training data
        return None
    return out


def _parse(text):
    """Parse the lightweight U| / C| / === format into clean conversations.
    We build the JSON ourselves — the model only emits cheap delimited text."""
    convos, cur = [], []
    for raw in (text or "").splitlines():
        s = raw.strip()
        if s.startswith("==="):                       # conversation separator
            if cur:
                convos.append(cur); cur = []
        elif s[:2] == "U|":
            cur.append({"role": "user", "content": s[2:].strip()})
        elif s[:2] == "C|":
            cur.append({"role": "assistant", "content": s[2:].strip()})
        elif cur and s:                               # continuation of the last turn (multi-line content)
            cur[-1]["content"] = (cur[-1]["content"] + " " + s).strip()
    if cur:
        convos.append(cur)
    return [cc for c in convos if (cc := _clean_convo(c))]


def gen_one(call_fn, system, case, k):
    try:
        convos = _parse(call_fn(system, gen_block(case, k)))
    except Exception as e:
        return [{"_error": repr(e)[:120], "topic": case["topic"]}]
    return [{"conversation": c, "topic": case["topic"], "category": case["category"]} for c in convos]


def run(cases_path, out_path, system, call_fn, per_case=150, batch=8, workers=4, resume=True, log=print):
    cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))
    out_path = Path(out_path)
    counts: dict[str, int] = {}
    if resume and out_path.exists():
        for l in out_path.open(encoding="utf-8"):
            try:
                t = json.loads(l).get("topic")
                if t:
                    counts[t] = counts.get(t, 0) + 1
            except Exception:
                pass
    # one call-unit per (case, needed-batch); over-shoots slightly, fine
    units = []
    for c in cases:
        need = per_case - counts.get(c["topic"], 0)
        units += [c] * max(0, math.ceil(need / batch))
    target = len(cases) * per_case
    have = sum(min(v, per_case) for v in counts.values())
    log(f"{len(cases)} cases x {per_case} = {target:,} target | have {have:,} | {len(units):,} calls of {batch}")

    total = sum(counts.values())
    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        for i in range(0, len(units), workers):
            for recs in ex.map(lambda c: gen_one(call_fn, system, c, batch), units[i:i + workers]):
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    total += "conversation" in r
            f.flush()
            log(f"  calls {min(i + workers, len(units)):,}/{len(units):,} | {total:,} conversations")
    log(f"DONE: {total:,} conversations -> {out_path}")
    return total


def sample(cases_path, system, call_fn, k=3, n_cases=3, log=print):
    cases = json.loads(Path(cases_path).read_text(encoding="utf-8"))[:n_cases]
    for c in cases:
        log(f"\n===== {c['category']} / {c['topic']} =====")
        for rec in gen_one(call_fn, system, c, k):
            if "conversation" not in rec:
                log(f"  FAIL: {rec}"); continue
            log("  --- convo ---")
            for m in rec["conversation"]:
                who = "U" if m["role"] == "user" else "chad"
                log(f"   {who:>4}: {m['content']}")
