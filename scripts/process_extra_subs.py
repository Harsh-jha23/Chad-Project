"""Clean the 14 recovered Indian subs and append them to pretrain_clean/.

Runs the SAME pipeline as the main corpus: iter_comments (decompress + clean +
romanized) -> clean_pretrain_doc (strip junk, drop non-Latin/boilerplate/short) ->
exact-dedup -> appended as new shards (numbered after the existing ones).

    .venv/bin/python scripts/process_extra_subs.py
"""

import json
from pathlib import Path

from v3gpt.data.reddit_dumps import iter_comments
from v3gpt.data.text import clean_pretrain_doc

EXTRA = Path("data/raw/reddit_dumps_extra/reddit/subreddits25")
OUT = Path("data/processed/pretrain_clean")
SHARD_BYTES = 500_000_000
WANT = {
    "jee", "neet", "jee27tards", "vitards", "cuetards", "bitsatards", "ndatards",
    "medicoretards", "ipmattards", "iattards", "abcdesis", "desimemes", "kollywood", "tollywood",
}


class ShardWriter:
    def __init__(self, out_dir: Path, max_bytes: int, start_idx: int):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.dir, self.max, self.idx, self.bytes = out_dir, max_bytes, start_idx, 0
        self.fh = (out_dir / f"shard_{self.idx:04d}.jsonl").open("w", encoding="utf-8")

    def write(self, rec: dict):
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        nb = len(line.encode("utf-8"))
        if self.bytes + nb > self.max:
            self.fh.close()
            self.idx += 1
            self.fh = (self.dir / f"shard_{self.idx:04d}.jsonl").open("w", encoding="utf-8")
            self.bytes = 0
        self.fh.write(line)
        self.bytes += nb

    def close(self):
        self.fh.close()


def main() -> None:
    existing = sorted(OUT.glob("shard_*.jsonl"))
    start = (int(existing[-1].stem.split("_")[1]) + 1) if existing else 0
    print(f"appending extra subs starting at shard_{start:04d}")

    writer = ShardWriter(OUT, SHARD_BYTES, start)
    seen: set[int] = set()
    kept = chars = 0

    for sub in sorted(WANT):
        fp = next((p for p in EXTRA.glob("*_comments.zst")
                   if p.name[: -len("_comments.zst")].lower() == sub), None)
        if fp is None:
            print(f"  (missing: {sub})")
            continue
        n = 0
        for body in iter_comments(fp):
            text = clean_pretrain_doc(body)
            if text is None:
                continue
            h = hash(text)
            if h in seen:
                continue
            seen.add(h)
            writer.write({"text": text, "source": f"reddit_{fp.name[:-len('_comments.zst')]}"})
            kept += 1
            chars += len(text)
            n += 1
        print(f"  r/{fp.name[:-len('_comments.zst')]:16s} +{n:,}", flush=True)

    writer.close()
    print(f"\nDONE: appended {kept:,} docs, ~{chars // 4:,} tokens (shards {start:04d}+)")


if __name__ == "__main__":
    main()
