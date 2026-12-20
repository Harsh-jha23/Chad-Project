"""Second-pass deep clean of the pretraining corpus.

Reads data/processed/pretrain/ shards and writes cleaned ~500 MB shards to
data/processed/pretrain_clean/. Per doc it applies clean_pretrain_doc (strip
junk tags/entities/placeholders/quotes; drop non-Latin / mod-bot boilerplate /
too-short / symbol-spam) and drops exact duplicates with a Bloom filter
(fixed ~170 MB, so it can't exhaust RAM). WhatsApp docs are excluded for now.

    .venv/bin/python scripts/clean_corpus.py
"""

import json
import math
from collections import Counter
from pathlib import Path

from v3gpt.data.text import clean_pretrain_doc

SRC = Path("data/processed/pretrain")
OUT = Path("data/processed/pretrain_clean")
SHARD_BYTES = 500_000_000


class Bloom:
    """Approximate 'seen this string before?' set in fixed memory (for dedup).

    ~1% false-positive rate => ~1% of unique docs may be wrongly dropped as dupes,
    which is fine for a 4B-token corpus and avoids a multi-GB exact set.
    """

    def __init__(self, n: int, fp: float = 0.01):
        self.m = max(8, int(-n * math.log(fp) / (math.log(2) ** 2)))
        self.k = max(1, round(self.m / n * math.log(2)))
        self.bits = bytearray((self.m + 7) // 8)

    def seen(self, s: str) -> bool:
        a = hash(s) & 0x7FFFFFFFFFFFFFFF
        b = (hash(s + "\x01") & 0x7FFFFFFFFFFFFFFF) | 1   # second independent hash
        already = True
        for i in range(self.k):
            pos = (a + i * b) % self.m
            byte, mask = pos >> 3, 1 << (pos & 7)
            if not self.bits[byte] & mask:
                already = False
                self.bits[byte] |= mask
        return already


class ShardWriter:
    def __init__(self, out_dir: Path, max_bytes: int):
        out_dir.mkdir(parents=True, exist_ok=True)
        self.dir, self.max, self.idx, self.bytes = out_dir, max_bytes, 0, 0
        self.fh = (out_dir / "shard_0000.jsonl").open("w", encoding="utf-8")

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

    def close(self) -> int:
        self.fh.close()
        return self.idx + 1


def main() -> None:
    writer = ShardWriter(OUT, SHARD_BYTES)
    bloom = Bloom(140_000_000, fp=0.01)
    kept = chars = 0
    drop = Counter()

    for shard in sorted(SRC.glob("shard_*.jsonl")):
        with shard.open(encoding="utf-8") as f:
            for line in f:
                try:
                    o = json.loads(line)
                except json.JSONDecodeError:
                    drop["parse_error"] += 1
                    continue
                if o.get("source") == "whatsapp":
                    drop["whatsapp_excluded"] += 1
                    continue
                text = clean_pretrain_doc(o.get("text", ""))
                if text is None:
                    drop["cleaned_out"] += 1
                    continue
                if bloom.seen(text):
                    drop["duplicate"] += 1
                    continue
                writer.write({"text": text, "source": o.get("source", "unknown")})
                kept += 1
                chars += len(text)
        print(f"  {shard.name} | kept so far {kept:,}", flush=True)

    n = writer.close()
    print(f"\nDONE: {n} shards | kept {kept:,} docs | ~{chars // 4:,} tokens -> {OUT}/")
    print("dropped:", dict(drop))


if __name__ == "__main__":
    main()
