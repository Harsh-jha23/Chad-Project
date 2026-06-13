"""Pack the TRAIN split (~3.8B tokens) into train.bin for the Azure run.

Streams the corpus, keeps docs assigned to 'train' by the SAME crc32 split rule as
notebook 07 (so it's exactly the 99% complement of val/test), tokenizes them, and
writes a uint16 token stream (EOT-separated) to data/processed/split/train.bin.
Writes incrementally so it never holds the whole thing in memory.
~25 min, multi-core (warms the Mac).
"""

import json
import time
import zlib
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data" / "processed" / "pretrain"
OUT = ROOT / "data" / "processed" / "split" / "train.bin"
tok = Tokenizer.from_file(str(ROOT / "artifacts" / "tokenizer.json"))
EOT = tok.token_to_id("<|endoftext|>")
VAL_FRAC, TEST_FRAC = 0.005, 0.005


def is_train(text: str, source: str) -> bool:
    return zlib.crc32((source + "\x00" + text).encode("utf-8")) / 0xFFFFFFFF >= VAL_FRAC + TEST_FRAC


def main() -> None:
    shards = sorted(CORPUS.glob("shard_*.jsonl"))
    batch: list[str] = []
    total = 0
    t0 = time.time()

    with open(OUT, "wb") as out:
        def flush():
            nonlocal total
            if not batch:
                return
            ids = []
            for enc in tok.encode_batch(batch):
                ids.extend(enc.ids)
                ids.append(EOT)               # separate documents
            out.write(np.array(ids, dtype=np.uint16).tobytes())
            total += len(ids)
            batch.clear()

        for si, shard in enumerate(shards):
            with shard.open(encoding="utf-8") as fh:
                for line in fh:
                    try:
                        o = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if is_train(o["text"], o["source"]):
                        batch.append(o["text"])
                        if len(batch) >= 10000:
                            flush()
            print(f"  shard {si+1}/{len(shards)} | {total:,} tokens | {time.time()-t0:.0f}s", flush=True)
        flush()

    print(f"DONE: {total:,} tokens (~{total/1e9:.2f}B) -> {OUT} ({OUT.stat().st_size/1e9:.1f} GB)")


if __name__ == "__main__":
    main()
