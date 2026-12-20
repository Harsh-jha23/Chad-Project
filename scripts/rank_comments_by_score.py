"""Rank EVERY comment across all (non-NSFW) Indian sub dumps by its own upvotes.

Comment score only — we do not care about the post's score. One streaming pass,
a bounded top-N min-heap PER SUB (so r/india can't drown out smaller subs and
memory stays O(subs x N)), then merge + global sort. This is exact for the global
top-K as long as PER_SUB_TOP >= K: no sub contributes more than PER_SUB_TOP to the
global head, so nothing in the true top-K is ever dropped.

Parallelized one process per dump file across all cores. ~130M comments / 20GB
compressed finishes in single-digit minutes.

    .venv/bin/python scripts/rank_comments_by_score.py
"""

import heapq
import json
import re
from multiprocessing import Pool
from pathlib import Path

from v3gpt.data.persona import iter_clean_comments

DUMP_DIRS = [
    Path("data/raw/reddit_dumps/reddit/subreddits25"),
    Path("data/raw/reddit_dumps_extra/reddit/subreddits25"),
]
OUT_DIR = Path("data/processed/persona")
PER_SUB_TOP = 3000      # keep this many top-scored comments per sub
GLOBAL_WRITE = 100_000  # write this many of the global head to the main file

# Same NSFW sub filter as the pretrain pipeline — porn-sub comments are spam/links.
_NSFW = re.compile(
    r"nude|cum|gays?|sex|nsfw|porn|tinder|slutty|gonewild|boobs|models|thots?|"
    r"fap|hentai|dick|onlyfans|hotwife|incest|desigirl|goddess|sissies|horny|"
    r"exnude|gonewild|roleplay|miso",
    re.I,
)


def sub_of(path: Path) -> str:
    return path.name.replace("_comments.zst", "")


def top_for_file(path_str: str) -> dict:
    """Worker: stream one dump, return its top PER_SUB_TOP comments by score."""
    path = Path(path_str)
    sub = sub_of(path)
    heap: list[tuple[int, int, dict]] = []  # min-heap of (score, tie, record)
    scanned = 0
    try:
        for i, c in enumerate(iter_clean_comments(path)):
            scanned += 1
            rec = (c.score, i, {"score": c.score, "sub": sub, "id": c.id,
                                "parent_id": c.parent_id, "body": c.body})
            if len(heap) < PER_SUB_TOP:
                heapq.heappush(heap, rec)
            elif c.score > heap[0][0]:
                heapq.heapreplace(heap, rec)
    except Exception as e:  # a corrupt tail shouldn't lose the whole sub
        print(f"  {sub}: stopped early ({repr(e)[:60]})")
    return {"sub": sub, "scanned": scanned, "top": [r[2] for r in heap]}


def main() -> None:
    files = sorted(
        str(p) for d in DUMP_DIRS if d.exists()
        for p in d.glob("*_comments.zst") if not _NSFW.search(sub_of(p))
    )
    skipped = sorted(
        sub_of(p) for d in DUMP_DIRS if d.exists()
        for p in d.glob("*_comments.zst") if _NSFW.search(sub_of(p))
    )
    print(f"processing {len(files)} subs | skipping {len(skipped)} NSFW: {skipped}")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    pool_recs: list[dict] = []
    total_scanned = 0
    with Pool() as pool:
        for res in pool.imap_unordered(top_for_file, files):
            pool_recs.extend(res["top"])
            total_scanned += res["scanned"]
            print(f"  {res['sub']:28s} scanned {res['scanned']:>9,}  kept {len(res['top']):>5,}  "
                  f"(pool {len(pool_recs):,})")

    pool_recs.sort(key=lambda r: r["score"], reverse=True)
    print(f"\nscanned {total_scanned:,} comments -> merged pool {len(pool_recs):,}")

    out = OUT_DIR / "top_comments_by_score.jsonl"
    with out.open("w", encoding="utf-8") as f:
        for r in pool_recs[:GLOBAL_WRITE]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote global top {min(GLOBAL_WRITE, len(pool_recs)):,} -> {out}")

    # Human-readable preview of the very top, to eyeball the ceiling right now.
    prev = OUT_DIR / "top_comments_preview.txt"
    with prev.open("w", encoding="utf-8") as f:
        for r in pool_recs[:400]:
            f.write(f"[{r['score']:>6}] r/{r['sub']}: {r['body']}\n")
    print(f"wrote top-400 preview -> {prev}")

    print("\n=== global top 30 ===")
    for r in pool_recs[:30]:
        print(f"[{r['score']:>6}] r/{r['sub']:18s} {r['body'][:120]}")


if __name__ == "__main__":
    main()
