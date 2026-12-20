"""Build the distill input: ALL subs, NO safety/moderation. Only the drops you asked for:
reddit-mentions, media/url refs, exact-dups, and ONLY-too-long (>35 words) length.

Short one-liners are NOW KEPT (min lowered to 1 word) — gold like "Sigma male spotted" stays.
Exact-dups keep the FIRST copy (the gold is preserved) and we record how many times each
unique response appeared = a REUSABILITY signal (versatile viral memes repeat a lot).

Every drop -> its own audit file in data/distill/dropped/<filter>.txt.

    .venv/bin/python scripts/build_distill_subset.py
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, "src")
from v3gpt.data.text import is_romanized

OUT = Path("data/distill")
DROP = OUT / "dropped"

REDDIT = re.compile(r"\breddit|subreddit|\br/[a-z]\w+|upvot|downvot|karma|\bmods?\b|cross.?post|this sub|\bOP\b", re.I)
USERNAME = re.compile(r"(?<![A-Za-z0-9])/?u/[A-Za-z0-9][A-Za-z0-9_-]{1,}", re.I)  # reddit usernames: u/xxx, /u/xxx
MEDIA = re.compile(r"https?://|www\.|\.(jpg|jpeg|png|gif|mp4)|\bimg\b|image|\bphoto|\bvideo|screenshot|\bpic\b|\bclip\b|👇|link in|in the (video|pic|clip)|us video|ye video|is video", re.I)
MAXW = 35   # ONLY drop the long junk (you confirmed long = junk). No minimum-length drop.


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/processed/upvotes_greater_than_50",
                    help="source upvotes_greater_than_* folder (reads merged.jsonl inside)")
    a = ap.parse_args()
    SRC = Path(a.src) / "merged.jsonl"
    print(f"source: {SRC}")
    rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    DROP.mkdir(parents=True, exist_ok=True)
    for old in DROP.glob("*.txt"):       # wipe stale audit files so the folder ONLY shows current drops
        old.unlink()
    buckets = {"too_long": [], "non_hinglish": [], "reddit_mention": [], "reddit_username": [], "media_ref": []}
    clean = []

    for r in rows:
        a = r["response"].strip()
        tag = f"[{r['upvotes']}|r/{r['source']}] {a}"
        w = a.split()
        if len(w) == 0 or len(w) > MAXW:
            if len(w) > MAXW:
                buckets["too_long"].append(tag)
            continue
        if not is_romanized(a):
            buckets["non_hinglish"].append(tag); continue
        if REDDIT.search(a):
            buckets["reddit_mention"].append(tag); continue
        if USERNAME.search(a):
            buckets["reddit_username"].append(tag); continue
        if MEDIA.search(a):
            buckets["media_ref"].append(tag); continue
        clean.append({"response": a, "upvotes": r["upvotes"], "source": r["source"]})

    # freq = how many times each unique response appeared in the clean pool (reusability signal)
    freq = Counter(c["response"].lower() for c in clean)
    seen, kept, dup_lines = set(), [], []
    for c in clean:
        k = c["response"].lower()
        if k in seen:
            continue
        seen.add(k)
        c["freq"] = freq[k]
        kept.append(c)
    for k, n in freq.items():
        if n > 1:
            dup_lines.append(f"({n}x kept-1) {k}")
    dup_lines.sort(key=lambda s: -int(s.split("x")[0][1:]))

    for name, items in buckets.items():
        (DROP / f"{name}.txt").write_text(f"# {len(items):,} dropped by `{name}`\n\n" + "\n".join(items), encoding="utf-8")
    (DROP / "duplicate.txt").write_text(
        f"# {len(dup_lines):,} responses repeated >1x. ONE copy of EACH is KEPT in the subset; "
        f"only the extra copies are removed. The Nx count = reusability (high = versatile meme).\n\n"
        + "\n".join(dup_lines), encoding="utf-8")

    kept.sort(key=lambda r: -r["upvotes"])
    print(f"in {len(rows):,}  ->  KEPT {len(kept):,} unique responses for the LLM")
    print("drops (audit in data/distill/dropped/):")
    for name, items in buckets.items():
        print(f"  {name:14}: {len(items):>7,}")
    print(f"  duplicate (extra copies removed, 1 kept each): {len(clean)-len(kept):,}")

    for model in ("gpt", "deepseek"):
        (OUT / model).mkdir(parents=True, exist_ok=True)
    g = [r for i, r in enumerate(kept) if i % 2 == 0]
    ds = [r for i, r in enumerate(kept) if i % 2 == 1]
    (OUT / "gpt" / "subset.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in g), encoding="utf-8")
    (OUT / "deepseek" / "subset.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ds), encoding="utf-8")
    print(f"split -> gpt {len(g):,} | deepseek {len(ds):,}")


if __name__ == "__main__":
    main()
