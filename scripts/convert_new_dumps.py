"""Decompress the newly-downloaded sub dumps to clean JSONL (one file per sub).

Reuses the same hygiene as the rest of the pipeline (iter_clean_comments: romanized,
non-bot, length-bounded, no boilerplate). Keeps score + parent_id so these flow
straight into the ranking / Q/A-pair steps.

    .venv/bin/python scripts/convert_new_dumps.py
"""

import json
from pathlib import Path

from v3gpt.data.persona import iter_clean_comments

SRC = Path("data/raw/reddit_dumps_new")
OUT = Path("data/processed/persona/new_subs")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    dumps = sorted(SRC.rglob("*_comments.zst"))
    if not dumps:
        print(f"no dumps under {SRC} yet")
        return
    print(f"converting {len(dumps)} dumps -> {OUT}/\n")
    grand = 0
    for path in dumps:
        sub = path.name.replace("_comments.zst", "")
        kept = []
        try:
            for c in iter_clean_comments(path):
                kept.append({"score": c.score, "sub": sub, "id": c.id,
                             "parent_id": c.parent_id, "body": c.body})
        except Exception as e:
            print(f"  r/{sub}: stopped early ({repr(e)[:50]})")
        (OUT / f"{sub}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
        grand += len(kept)
        top = sorted(kept, key=lambda r: r["score"], reverse=True)[:2]
        print(f"  r/{sub:18s} {len(kept):>7,} clean comments")
        for t in top:
            print(f"        [{t['score']}] {t['body'][:90]}")
    print(f"\nDONE: {grand:,} clean comments across {len(dumps)} subs -> {OUT}/")


if __name__ == "__main__":
    main()
