"""Transform engine — small id-keyed batches (5/call), threaded, resumable.

Each notebook supplies its own `call_fn(system, user) -> str`. We send up to
`batch_size` Reddit pairs per call (numbered), expect a JSON object keyed by
number ({"1":{user,bot},...}), validate every id came back, and retry only the
misses as their own batch — so fewer calls (RPM relief) with no silent misalignment.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_OBJ = re.compile(r"\{.*\}", re.S)


def _extract(text):
    m = _OBJ.search(text or "")
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None


def user_block(batch):
    return "\n\n".join(
        f"PAIR {i + 1}:\nCONTEXT: {p['prompt']}\nREPLY: {p['response']}" for i, p in enumerate(batch))


def _call_batch(call_fn, system, batch):
    """Return list aligned to batch: {user,bot} or None per item (by id)."""
    obj = _extract(call_fn(system, user_block(batch)))
    out = []
    for i in range(len(batch)):
        it = obj.get(str(i + 1)) if isinstance(obj, dict) else None
        if isinstance(it, dict) and str(it.get("user", "")).strip() and str(it.get("bot", "")).strip():
            out.append({"user": str(it["user"]).strip(), "bot": str(it["bot"]).strip()})
        else:
            out.append(None)
    return out


def transform_batch(call_fn, system, batch):
    try:
        res = _call_batch(call_fn, system, batch)
    except Exception as e:
        return [{"_error": repr(e)[:120], "src": p} for p in batch]
    miss = [i for i, r in enumerate(res) if r is None]
    if miss:                                            # one retry, just the misses
        try:
            retry = _call_batch(call_fn, system, [batch[i] for i in miss])
            for j, i in enumerate(miss):
                if retry[j] is not None:
                    res[i] = retry[j]
        except Exception:
            pass
    recs = []
    for p, r in zip(batch, res):
        if r is None:
            recs.append({"_bad": True, "src": p})
        else:
            r["src_upvotes"] = p.get("upvotes")
            recs.append(r)
    return recs


def run(subset_path, out_path, system, call_fn, batch_size=5, workers=4, limit=None, resume=True, log=print):
    subset_path, out_path = Path(subset_path), Path(out_path)
    pairs = [json.loads(l) for l in subset_path.open(encoding="utf-8")]
    if limit:
        pairs = pairs[:limit]
    done = sum(1 for _ in out_path.open(encoding="utf-8")) if (resume and out_path.exists()) else 0
    if not resume:
        out_path.write_text("", encoding="utf-8")
    todo = pairs[done:]
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    log(f"{len(pairs):,} pairs | done {done:,} | todo {len(todo):,} in {len(batches):,} batches/{batch_size} | {workers} workers")
    ok = bad = 0
    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        for bi in range(0, len(batches), workers):
            for recs in ex.map(lambda b: transform_batch(call_fn, system, b), batches[bi:bi + workers]):
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    ok += "user" in r
                    bad += "user" not in r
            f.flush()
            if (bi // workers) % 5 == 0:
                log(f"  ~{ok + bad:,}/{len(todo):,}  ok={ok} bad={bad}")
    log(f"DONE: {ok:,} good, {bad:,} bad -> {out_path}")
    return ok, bad


def sample(subset_path, system, call_fn, n=10, batch_size=5, log=print):
    """Eyeball the voice on n examples before the full run."""
    pairs = [json.loads(l) for l in Path(subset_path).open(encoding="utf-8")][:n]
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        for p, r in zip(chunk, transform_batch(call_fn, system, chunk)):
            log("\n--- raw ---")
            log(f"  CONTEXT: {p['prompt'][:110]}")
            log(f"  REPLY  : {p['response'][:110]}")
            if "user" in r:
                log(f"  USER -> {r['user']}")
                log(f"  BOT  -> {r['bot']}")
            else:
                log(f"  FAIL -> {r}")
