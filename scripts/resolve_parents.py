"""Attach each top comment's parent-comment text, so it reads as a Q/A pair.

`top_comments_by_score.jsonl` has each comment's `parent_id` but not the parent's
text. The parent lives in the SAME sub's dump, so per sub we collect the parent
ids we need, stream the dump once, and capture just those bodies (O(needed) mem).

Parents are `t1_<id>` (a comment we CAN resolve) or `t3_<id>` (the post — no
submissions on disk, so prompt stays null). Parent bodies use the light
markdown/url strip only (not the romanized/length gate) so short-but-useful
context still resolves.

    .venv/bin/python scripts/resolve_parents.py
"""

import json
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

from v3gpt.data.reddit import clean_comment
from v3gpt.data.reddit_dumps import read_lines_zst

POOL = Path("data/processed/persona/top_comments_by_score.jsonl")
DUMP_DIRS = [
    Path("data/raw/reddit_dumps/reddit/subreddits25"),
    Path("data/raw/reddit_dumps_extra/reddit/subreddits25"),
]
OUT = Path("data/processed/persona/top_comments_qa.jsonl")
PREVIEW = Path("data/processed/persona/top_comments_qa_preview.txt")


def dump_path(sub: str) -> Path | None:
    for d in DUMP_DIRS:
        p = d / f"{sub}_comments.zst"
        if p.exists():
            return p
    return None


def resolve_one(args: tuple[str, str, list[str]]) -> tuple[str, dict]:
    """Worker: stream one sub's dump, return {bare_id: body} for the needed ids."""
    sub, path_str, needed = args
    want = set(needed)
    found: dict[str, str] = {}
    try:
        for line in read_lines_zst(path_str):
            if not line:
                continue
            try:
                c = json.loads(line)
            except json.JSONDecodeError:
                continue
            cid = c.get("id")
            if cid in want:
                found[cid] = clean_comment(c.get("body", ""))
                if len(found) == len(want):
                    break  # got every parent we needed for this sub
    except Exception as e:
        print(f"  {sub}: stopped early ({repr(e)[:60]})")
    return sub, found


def main() -> None:
    rows = [json.loads(l) for l in POOL.open(encoding="utf-8")]
    print(f"loaded {len(rows):,} top comments")

    # Per sub, the bare parent ids we must resolve (t1_ only — t3_ is the post).
    needed: dict[str, set[str]] = defaultdict(set)
    n_t1 = n_t3 = 0
    for r in rows:
        pid = r["parent_id"]
        if pid.startswith("t1_"):
            needed[r["sub"]].add(pid[3:]); n_t1 += 1
        else:
            n_t3 += 1
    print(f"  reply-to-comment (resolvable): {n_t1:,} | reply-to-post (no text): {n_t3:,}")

    jobs = [(sub, str(p), list(ids)) for sub, ids in needed.items() if (p := dump_path(sub))]
    print(f"  streaming {len(jobs)} subs to resolve parents...")

    parents: dict[str, dict[str, str]] = {}
    with Pool() as pool:
        for sub, found in pool.imap_unordered(resolve_one, jobs):
            parents[sub] = found
            print(f"  {sub:24s} resolved {len(found):,}/{len(needed[sub]):,}")

    resolved = 0
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            pid = r["parent_id"]
            prompt = parents.get(r["sub"], {}).get(pid[3:]) if pid.startswith("t1_") else None
            if prompt:
                resolved += 1
            f.write(json.dumps({
                "score": r["score"], "sub": r["sub"],
                "prompt": prompt or None, "response": r["body"],
                "parent_kind": "comment" if pid.startswith("t1_") else "post",
                "id": r["id"], "parent_id": pid,
            }, ensure_ascii=False) + "\n")
    print(f"\nresolved {resolved:,}/{len(rows):,} into real Q/A pairs -> {OUT}")

    # Readable preview: highest-scored RESOLVED pairs.
    pairs = [json.loads(l) for l in OUT.open(encoding="utf-8")]
    pairs = [p for p in pairs if p["prompt"]]
    pairs.sort(key=lambda p: p["score"], reverse=True)
    with PREVIEW.open("w", encoding="utf-8") as f:
        for p in pairs[:400]:
            f.write(f"[{p['score']}] r/{p['sub']}\n  Q: {p['prompt']}\n  A: {p['response']}\n\n")
    print(f"wrote top-400 resolved Q/A preview -> {PREVIEW}")
    print("\n=== 12 highest-scored resolved Q/A pairs ===")
    for p in pairs[:12]:
        print(f"\n[{p['score']}] r/{p['sub']}")
        print(f"  Q: {p['prompt'][:140]}")
        print(f"  A: {p['response'][:140]}")


if __name__ == "__main__":
    main()
