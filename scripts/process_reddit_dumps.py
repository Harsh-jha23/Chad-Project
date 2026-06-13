"""Process the downloaded Indian Reddit dumps into the pretraining corpus.

Streams every curated subreddit's `*_comments.zst`, cleans each comment (markdown,
URLs, bots, [removed]/[deleted], romanized-only), and appends to one JSONL.
Skips obvious NSFW/porn subs (low-quality spam text, not useful for the model).

    .venv/bin/python scripts/process_reddit_dumps.py
"""

import json
import re
from pathlib import Path

from v3gpt.data.reddit_dumps import iter_comments

DUMP_DIR = Path("data/raw/reddit_dumps/reddit/subreddits25")
LIST_FILE = Path("data/INDIA_subreddits_found.txt")
OUT = Path("data/processed/reddit.jsonl")

# Drop NSFW/porn subs — their comments are spam/links, not language we want to learn.
_NSFW = re.compile(r"nude|cum|gays?|sex|nsfw|porn|tinder|slutty|gonewild|boobs|models|thots?|fap|hentai|dick|onlyfans", re.I)


def main() -> None:
    names = [m.group(1) for line in LIST_FILE.open() if (m := re.search(r"r/(\S+)", line))]
    targets = [n for n in names if not _NSFW.search(n)]
    skipped = [n for n in names if _NSFW.search(n)]
    print(f"processing {len(targets)} subs | skipped {len(skipped)} NSFW: {skipped}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    total_comments = total_tokens = 0
    with OUT.open("w", encoding="utf-8") as f:
        for name in targets:
            path = DUMP_DIR / f"{name}_comments.zst"
            if not path.exists():
                continue
            count = chars = 0
            try:
                for body in iter_comments(path):
                    f.write(json.dumps({"text": body, "source": f"reddit_{name}"}, ensure_ascii=False) + "\n")
                    count += 1
                    chars += len(body)
            except Exception as e:
                print(f"  r/{name}: stopped early ({repr(e)[:50]})")
            total_comments += count
            total_tokens += chars // 4
            print(f"  r/{name:24s} {count:>9,} comments  ~{chars//4:>11,} tok  | running ~{total_tokens:,}")

    print(f"\nDONE: {total_comments:,} comments, ~{total_tokens:,} tokens -> {OUT}")


if __name__ == "__main__":
    main()
