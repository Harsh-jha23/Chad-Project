"""Backtranslation distill engine (multi-query) — pass N real Hinglish comments per call,
get back per-item {"q":[up to 3 relevant queries], "a":...} (keep) or {"drop":reason}.
id-keyed, threaded, resumable, retries only the MISSING items (not drops). Each notebook
supplies its own call_fn(system, user). Query COUNT is relevance-driven (the LLM gives only
as many as genuinely fit), so versatile memes get more queries automatically.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_ITEM = re.compile(r"^#\s*(\d+)")


def _parse_delimited(text):
    """Parse the token-cheap '#n / Q| / A| / G| / D|' format into {n: {...}}."""
    items, cur = {}, None
    for line in (text or "").splitlines():
        s = line.strip()
        m = _ITEM.match(s)
        if m:
            cur = int(m.group(1))
            items[cur] = {"q": [], "a": None, "gif": None, "drop": None}
            continue
        if cur is None or len(s) < 2:
            continue
        tag, rest = s[:2], s[2:].strip()
        if tag == "Q|":
            items[cur]["q"].append(rest)
        elif tag == "A|":
            items[cur]["a"] = rest
        elif tag == "G|":
            items[cur]["gif"] = rest
        elif tag == "D|":
            items[cur]["drop"] = rest
    return items


def user_block(batch):
    return "\n".join(f"{i + 1}. {c['response']}" for i, c in enumerate(batch))


def _call_batch(call_fn, system, batch):
    """Return list aligned to batch: {q:[...],a,gif?} | {_drop} | None(missing), per item."""
    parsed = _parse_delimited(call_fn(system, user_block(batch)))
    out = []
    for i in range(len(batch)):
        it = parsed.get(i + 1)
        if not it:
            out.append(None)
            continue
        qs = [q for q in it["q"] if q][:3]
        if qs and it["a"]:
            rec = {"q": qs, "a": it["a"]}
            if it["gif"]:
                rec["gif"] = it["gif"]
            out.append(rec)
        elif it["drop"]:
            out.append({"_drop": it["drop"]})
        else:
            out.append(None)
    return out


def distill_batch(call_fn, system, batch):
    try:
        res = _call_batch(call_fn, system, batch)
    except Exception as e:
        return [{"_error": repr(e)[:120], "src": p["response"]} for p in batch]
    miss = [i for i, r in enumerate(res) if r is None]
    if miss:                                              # one retry, only the missing items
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
            recs.append({"_bad": True, "src": p["response"]})
        elif "_drop" in r:
            recs.append({"_drop": r["_drop"], "src": p["response"]})
        else:
            rec = {"q": r["q"], "a": r["a"], "upvotes": p.get("upvotes"), "sub": p.get("source")}
            if "gif" in r:
                rec["gif"] = r["gif"]
            recs.append(rec)
    return recs


def run(subset_path, out_path, system, call_fn, batch_size=6, workers=6, limit=None, resume=True, log=print):
    subset_path, out_path = Path(subset_path), Path(out_path)
    pairs = [json.loads(l) for l in subset_path.open(encoding="utf-8")]
    if limit:
        pairs = pairs[:limit]
    done = sum(1 for _ in out_path.open(encoding="utf-8")) if (resume and out_path.exists()) else 0
    if not resume:
        out_path.write_text("", encoding="utf-8")
    todo = pairs[done:]
    batches = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    log(f"{len(pairs):,} comments | done {done:,} | todo {len(todo):,} in {len(batches):,} batches/{batch_size} | {workers} workers")
    kept = dropped = bad = queries = 0
    with out_path.open("a", encoding="utf-8") as f, ThreadPoolExecutor(max_workers=workers) as ex:
        for bi in range(0, len(batches), workers):
            for recs in ex.map(lambda b: distill_batch(call_fn, system, b), batches[bi:bi + workers]):
                for r in recs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                    if "q" in r:
                        kept += 1; queries += len(r["q"])
                    dropped += "_drop" in r
                    bad += "_bad" in r or "_error" in r
            f.flush()
            if (bi // workers) % 5 == 0:
                log(f"  ~{kept+dropped+bad:,}/{len(todo):,}  kept={kept} (queries={queries}) dropped={dropped} bad={bad}")
    log(f"DONE: kept {kept:,} responses -> {queries:,} query->reply pairs | dropped {dropped:,} | bad {bad:,} -> {out_path}")
    return kept, queries, dropped, bad


def sample(subset_path, system, call_fn, n=10, batch_size=6, random_pick=True, log=print):
    """Eyeball the prompt on n RANDOM comments (same path the full run uses) before mass."""
    import random
    allp = [json.loads(l) for l in Path(subset_path).open(encoding="utf-8")]
    pairs = random.sample(allp, min(n, len(allp))) if random_pick else allp[:n]
    for i in range(0, len(pairs), batch_size):
        chunk = pairs[i:i + batch_size]
        for p, r in zip(chunk, distill_batch(call_fn, system, chunk)):
            log("\n--- comment ---")
            log(f"  [{p.get('upvotes')}|r/{p.get('source')}] {p['response'][:110]}")
            if "q" in r:
                for qq in r["q"]:
                    log(f"  U -> {qq}")
                g = f"  <gif>{r['gif']}</gif>" if r.get("gif") else ""
                log(f"  C -> {r['a']}{g}")
            elif "_drop" in r:
                log(f"  DROP -> {r['_drop']}")
            else:
                log(f"  FAIL -> {r}")
