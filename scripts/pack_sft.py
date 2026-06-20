"""Pack the SFT pairs into train.bin / val.bin for train_tpu.py (warm-start SFT v1).

Chat template (real single-token role markers already in the tokenizer):
    <|user|> {prompt} <|assistant|> {response} <|endoftext|>
Assembled by token id so the role markers are guaranteed single tokens, then
written as a flat uint16 stream — byte-identical format to pack_train.py, so the
existing TPU trainer reads it with zero changes.

No loss masking (v1 is deliberately the lazy/fast version: the model trains on the
whole sequence). That's the first quality lever for v1.5.

    .venv/bin/python scripts/pack_sft.py
"""

import json
import random
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

SRC = Path("data/processed/upvotes_greater_than_25/merged.jsonl")
OUT = Path("data/processed/sft_v1")
TOK = Tokenizer.from_file("artifacts/tokenizer.json")
USER, ASSISTANT, EOT = 2, 3, 0     # <|user|>, <|assistant|>, <|endoftext|>
VAL_N = 1500                        # held-out chat pairs for val-loss / best.pt selection


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pairs = [(r["prompt"], r["response"]) for r in
             (json.loads(l) for l in SRC.open(encoding="utf-8")) ]
    random.seed(1337)
    random.shuffle(pairs)                       # break the upvote-sorted locality
    val, train = pairs[:VAL_N], pairs[VAL_N:]
    print(f"{len(pairs):,} pairs -> train {len(train):,} | val {len(val):,}")

    def pack(rows, path):
        prompts = TOK.encode_batch([p for p, _ in rows])
        resps = TOK.encode_batch([r for _, r in rows])
        stream = []
        for ep, er in zip(prompts, resps):
            stream.append(USER); stream.extend(ep.ids)
            stream.append(ASSISTANT); stream.extend(er.ids)
            stream.append(EOT)
        arr = np.array(stream, dtype=np.uint16)
        arr.tofile(path)
        return len(arr)

    nt = pack(train, OUT / "train.bin")
    nv = pack(val, OUT / "val.bin")
    (OUT / "meta.json").write_text(json.dumps({
        "template": "<|user|>{prompt}<|assistant|>{response}<|endoftext|>",
        "tokens": {"user": USER, "assistant": ASSISTANT, "eot": EOT},
        "train_examples": len(train), "val_examples": len(val),
        "train_tokens": nt, "val_tokens": nv, "loss_masked": False,
    }, indent=2))
    print(f"train.bin: {nt:,} tok ({nt/1e6:.1f}M) | val.bin: {nv:,} tok -> {OUT}/")
    print(f"avg {nt/len(train):.0f} tok/example")


if __name__ == "__main__":
    main()
