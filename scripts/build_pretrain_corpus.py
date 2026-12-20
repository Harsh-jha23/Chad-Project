"""Unify every current data source into ONE sharded pretraining corpus.

All current data is pretraining fodder (SFT/DPO will use new LLM-cleaned YouTube
data later). This collapses the mixed-schema mess into a single uniform format:

    {"text": "...", "source": "..."}   # one JSON object per line

sharded into ~500 MB files under data/processed/pretrain/, so nothing is a giant
unusable blob. `source` is kept (uniformly) so we can up-weight specific subs for
the "unhinged bro" vibe at training time.

    .venv/bin/python scripts/build_pretrain_corpus.py
"""

import json
from collections import Counter
from pathlib import Path

from v3gpt.data.text import is_romanized, normalize

PROC = Path("data/processed")
OUT = PROC / "pretrain"
SHARD_BYTES = 500_000_000  # ~500 MB per shard

# Sources already in {text, source} — stream straight through (already cleaned).
PASSTHROUGH = ["reddit.jsonl", "romanized_dump.jsonl", "documents.jsonl", "diwank_extra.jsonl"]


def gen_passthrough(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                o = json.loads(line)
            except json.JSONDecodeError:
                continue
            if o.get("text"):
                yield {"text": o["text"], "source": o.get("source", "unknown")}


def gen_whatsapp(path: Path):
    """Flatten each chat into one document of message texts (sender names dropped)."""
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                conv = json.loads(line)
            except json.JSONDecodeError:
                continue
            texts = [normalize(m.get("text", "")) for m in conv.get("messages", [])]
            texts = [t for t in texts if t and is_romanized(t)]
            if len(texts) >= 2:
                yield {"text": "\n".join(texts), "source": "whatsapp"}


class ShardWriter:
    def __init__(self, out_dir: Path, max_bytes: int):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.dir, self.max = out_dir, max_bytes
        self.idx, self.bytes = 0, 0
        self.fh = (self.dir / "shard_0000.jsonl").open("w", encoding="utf-8")

    def write(self, rec: dict):
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        b = len(line.encode("utf-8"))
        if self.bytes + b > self.max:
            self.fh.close()
            self.idx += 1
            self.fh = (self.dir / f"shard_{self.idx:04d}.jsonl").open("w", encoding="utf-8")
            self.bytes = 0
        self.fh.write(line)
        self.bytes += b

    def close(self):
        self.fh.close()
        return self.idx + 1


def main() -> None:
    writer = ShardWriter(OUT, SHARD_BYTES)
    total_docs = total_chars = 0
    by_source = Counter()

    sources = [(PROC / f, gen_passthrough) for f in PASSTHROUGH]
    sources.append((PROC / "whatsapp.jsonl", gen_whatsapp))

    for path, gen in sources:
        if not path.exists():
            print(f"  (skip, missing: {path.name})")
            continue
        n = 0
        for rec in gen(path):
            writer.write(rec)
            total_docs += 1
            total_chars += len(rec["text"])
            by_source[rec["source"].split("_")[0]] += 1
            n += 1
        print(f"  {path.name:24s} -> {n:,} docs")

    n_shards = writer.close()
    print(f"\nDONE: {n_shards} shards | {total_docs:,} docs | ~{total_chars//4:,} tokens -> {OUT}/")
    print("by source (coarse):")
    for s, n in by_source.most_common():
        print(f"  {s:16s} {n:>12,}")


if __name__ == "__main__":
    main()
