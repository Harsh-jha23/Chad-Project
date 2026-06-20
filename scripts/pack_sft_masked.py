"""Pack generated chad conversations -> train.bin + train_mask.bin for train_tpu.py.

Multi-turn template (matches the model's chat tokens):
  <|user|>u1<|assistant|>a1<|endoftext|><|user|>u2<|assistant|>a2<|endoftext|>...
Loss mask = 1 only on chad's reply tokens + the <|endoftext|> after each (so the
model learns to GENERATE every assistant turn and STOP), 0 on user turns/markers.

Input defaults to all generated.jsonl under generation/ (gpt + deepseek combined).
Also accepts legacy single-turn {"user","bot"} records.

    .venv/bin/python scripts/pack_sft_masked.py [input.jsonl ...]
"""

import json
import random
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

GEN = Path("data/processed/sft_v2_humor/generation")
OUT = Path("data/processed/sft_v2")
TOK = Tokenizer.from_file("artifacts/tokenizer.json")
USER, ASSISTANT, EOT = 2, 3, 0
VAL_N = 1500


def convo_to_tokens(rec):
    """-> (token_ids, mask) for one record (multi-turn conversation or legacy pair)."""
    if "conversation" in rec:
        msgs = rec["conversation"]
    elif "user" in rec and "bot" in rec:
        msgs = [{"role": "user", "content": rec["user"]}, {"role": "assistant", "content": rec["bot"]}]
    else:
        return None
    toks, mask = [], []
    for m in msgs:
        ids = TOK.encode(m["content"]).ids
        if m["role"] == "user":
            toks += [USER, *ids]
            mask += [0] * (1 + len(ids))
        else:                                   # assistant: train on reply + EOT, not the marker
            toks += [ASSISTANT, *ids, EOT]
            mask += [0] + [1] * len(ids) + [1]
    return toks, mask


def main() -> None:
    paths = [Path(p) for p in sys.argv[1:]] or sorted(GEN.glob("*/generated.jsonl"))
    recs = []
    for p in paths:
        if p.exists():
            recs += [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()]
    recs = [r for r in recs if "conversation" in r or ("user" in r and "bot" in r)]
    random.seed(1337); random.shuffle(recs)
    print(f"{len(recs):,} records from {len(paths)} file(s): {[str(p) for p in paths]}")

    OUT.mkdir(parents=True, exist_ok=True)
    val, train = recs[:VAL_N], recs[VAL_N:]

    def pack(rows, stem):
        toks, mask = [], []
        n_conv = n_turns = 0
        for r in rows:
            tm = convo_to_tokens(r)
            if not tm:
                continue
            t, m = tm
            toks += t; mask += m
            n_conv += 1
            n_turns += sum(1 for x in r.get("conversation", [{}, {}]) if isinstance(x, dict) and x.get("role") == "assistant") or 1
        np.array(toks, dtype=np.uint16).tofile(OUT / f"{stem}.bin")
        np.array(mask, dtype=np.uint8).tofile(OUT / f"{stem}_mask.bin")
        return len(toks), sum(mask), n_conv

    nt, mt, ct = pack(train, "train")
    nv, mv, cv = pack(val, "val")
    (OUT / "meta.json").write_text(json.dumps({
        "multi_turn": True, "loss_masked": True,
        "template": "<|user|>u<|assistant|>a<|endoftext|>... (per turn)",
        "train_conversations": ct, "val_conversations": cv,
        "train_tokens": nt, "train_loss_tokens": mt, "val_tokens": nv,
    }, indent=2))
    print(f"train: {ct:,} convos, {nt:,} tok ({mt/nt:.0%} get loss) | val: {cv:,} convos, {nv:,} tok -> {OUT}/")
    print("upload data/processed/sft_v2/ to Kaggle; train_tpu.py auto-detects train_mask.bin -> response-only loss")


if __name__ == "__main__":
    main()
