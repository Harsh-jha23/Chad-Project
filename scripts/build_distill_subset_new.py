"""Build a NEW distill subset from the upvotes>25 pool (134k), EXCLUDING comments already
distilled (the 37k in the existing gpt+deepseek subsets). Same cleaning filters as
build_distill_subset.py. Output: data/distill/new/subset.jsonl  (top-N by upvotes).

    .venv/bin/python scripts/build_distill_subset_new.py [N]
"""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, "src")
from v3gpt.data.text import is_romanized

SRC = Path("data/processed/upvotes_greater_than_25/merged.jsonl")
USED = [Path("data/distill/gpt/subset.jsonl"), Path("data/distill/deepseek/subset.jsonl")]
OUT = Path("data/distill/new"); OUT.mkdir(parents=True, exist_ok=True)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 11000

REDDIT = re.compile(r"\breddit|subreddit|\br/[a-z]\w+|upvot|downvot|karma|\bmods?\b|cross.?post|this sub|\bOP\b", re.I)
USERNAME = re.compile(r"(?<![A-Za-z0-9])/?u/[A-Za-z0-9][A-Za-z0-9_-]{1,}", re.I)
MEDIA = re.compile(r"https?://|www\.|\.(jpg|jpeg|png|gif|mp4)|\bimg\b|image|\bphoto|\bvideo|screenshot|\bpic\b|\bclip\b|👇|link in|in the (video|pic|clip)|us video|ye video|is video", re.I)
MAXW = 35


def main():
    used = set()
    for u in USED:
        for l in u.open(encoding="utf-8"):
            used.add(json.loads(l)["response"].strip().lower())
    print(f"already-used comments: {len(used):,}")

    rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]
    seen, kept, drop = set(), [], 0
    for r in rows:
        a = r["response"].strip(); k = a.lower(); w = a.split()
        if not w or len(w) > MAXW:
            continue
        if k in used or k in seen:
            drop += 1; continue
        if not is_romanized(a) or REDDIT.search(a) or USERNAME.search(a) or MEDIA.search(a):
            continue
        seen.add(k)
        kept.append({"response": a, "upvotes": r["upvotes"], "source": r["source"]})
    kept.sort(key=lambda r: -r["upvotes"])
    kept = kept[:N]
    (OUT / "subset.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept), encoding="utf-8")
    print(f"in {len(rows):,} (>25 pool) | skipped {drop:,} already-used/dup | NEW subset {len(kept):,} -> {OUT}/subset.jsonl")
    print("upvote range:", kept[0]["upvotes"], "->", kept[-1]["upvotes"])


if __name__ == "__main__":
    main()
