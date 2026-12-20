"""Build SFT v3 = ALL roast convos + a DIVERSITY-SELECTED slice of the 1M Hinglish CSV,
blended so roast is ~--roast_frac of the loss tokens (a flavor, not the whole personality).

CSV selection is RULE-BASED, no LLM: greedy max-coverage on content-word + bigram shingles.
We process pairs in random order and keep one only if it introduces enough NEW shingles
vs everything kept so far (threshold lowered in passes until the target count is hit).
=> the subset spans many topics/phrasings, near-duplicate paraphrases get skipped, and
every kept pair is a real, relevant exchange (we never synthesize text).

Output: data/processed/sft_v3/{train,val}.bin + _mask.bin (loss on assistant tokens only).

    .venv/bin/python scripts/build_sft_v3.py [--roast_frac 0.22]
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import zlib
from array import array
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "data/raw_data_hf_kaggle/hinglish_conversations.csv"
GEN = ROOT / "data/processed/sft_v2_humor/generation"
OUT = ROOT / "data/processed/sft_v3"
TOK = Tokenizer.from_file(str(ROOT / "artifacts/tokenizer.json"))
USER, ASSISTANT, EOT = 2, 3, 0
VAL_N = 1500
csv.field_size_limit(10 ** 7)

# common Hinglish function words — excluded from unigram shingles so coverage tracks TOPIC, not glue
STOP = set("hai ho hu hoon ha ka ki ke ko se me mein ye yeh wo woh kya kyu kyun hi to toh na nahi nhi "
           "haan han bhi aur ek main mai tu tum aap par per ab abhi bas bhai yaar arre are oh acha".split())


def shingles(text: str) -> array:
    """content-word unigrams + all bigrams, hashed to int64 (array = compact)."""
    w = [t for t in "".join(c.lower() if (c.isalnum() or c.isspace()) else " " for c in text).split() if t]
    s = set()
    for x in w:
        if len(x) > 2 and x not in STOP:
            s.add(zlib.crc32(x.encode()))
    for a, b in zip(w, w[1:]):
        s.add(zlib.crc32(f"{a}|{b}".encode()))
    return array("q", sorted(s))


def convo_tokens(rec):
    msgs = rec["conversation"] if "conversation" in rec else \
        [{"role": "user", "content": rec["user"]}, {"role": "assistant", "content": rec["bot"]}]
    toks, mask = [], []
    for m in msgs:
        ids = TOK.encode(m["content"]).ids
        if m["role"] == "user":
            toks += [USER, *ids]; mask += [0] * (1 + len(ids))
        else:
            toks += [ASSISTANT, *ids, EOT]; mask += [0] + [1] * len(ids) + [1]
    return toks, mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roast_frac", type=float, default=0.22)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1) ALL roast convos + their loss-token count
    roast = [json.loads(l) for m in ("gpt", "deepseek")
             for l in (GEN / m / "generated.jsonl").open(encoding="utf-8") if '"conversation"' in l]
    roast_loss = sum(sum(convo_tokens(r)[1]) for r in roast)
    print(f"roast: {len(roast):,} convos | {roast_loss:,} loss-tokens")

    # 2) load + filter CSV (drop junk + length outliers)
    rows = []
    for row in csv.DictReader(CSV.open(encoding="utf-8")):
        i = (row.get("input") or "").strip(); o = (row.get("output") or "").strip()
        if 2 <= len(i.split()) <= 60 and 2 <= len(o.split()) <= 60 and o not in ("---",):
            rows.append((i, o))
    print(f"csv valid pairs: {len(rows):,}")

    # 3) target CSV count to hit roast_frac (measure avg csv loss tokens on a sample)
    samp = random.Random(0).sample(rows, 3000)
    avg_csv_loss = float(np.mean([sum(convo_tokens({"user": i, "bot": o})[1]) for i, o in samp]))
    target = min(int(roast_loss * (1 - a.roast_frac) / a.roast_frac / avg_csv_loss), len(rows))
    print(f"avg csv loss-tokens/pair ~ {avg_csv_loss:.1f} | target CSV pairs for roast={a.roast_frac:.0%}: {target:,}")

    # 4) DIVERSITY SELECT — greedy max shingle-coverage
    print("computing shingles (1-pass)...")
    sh = [shingles(i + " " + o) for i, o in rows]
    order = list(range(len(rows))); random.Random(1337).shuffle(order)
    covered, kept = set(), set()
    for T in (0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0):
        for idx in order:
            if idx in kept:
                continue
            s = sh[idx]
            if not s:
                continue
            new = sum(1 for x in s if x not in covered)
            if new / len(s) >= T:
                kept.add(idx); covered.update(s)
                if len(kept) >= target:
                    break
        print(f"  novelty>={T:.1f} -> kept {len(kept):,} | covered {len(covered):,} shingles")
        if len(kept) >= target:
            break
    sel = [rows[i] for i in kept]
    print(f"selected {len(sel):,} diverse CSV pairs")
    del sh, covered, kept, rows

    # 5) combine + shuffle + pack (loss-masked)
    recs = roast + [{"user": i, "bot": o} for i, o in sel]
    random.Random(1337).shuffle(recs)
    val, train = recs[:VAL_N], recs[VAL_N:]

    def pack(rs, stem):
        T_, M_ = [], []
        for r in rs:
            t, m = convo_tokens(r); T_ += t; M_ += m
        np.array(T_, dtype=np.uint16).tofile(OUT / f"{stem}.bin")
        np.array(M_, dtype=np.uint8).tofile(OUT / f"{stem}_mask.bin")
        return len(T_), int(np.sum(M_))

    nt, mt = pack(train, "train")
    nv, mv = pack(val, "val")
    total_loss = mt + mv
    meta = {"multi_turn": True, "loss_masked": True,
            "roast_convos": len(roast), "csv_pairs": len(sel),
            "roast_frac_target": a.roast_frac,
            "roast_loss_share": round(roast_loss / total_loss, 3),
            "train_records": len(train), "val_records": len(val),
            "train_tokens": nt, "train_loss_tokens": mt, "val_tokens": nv}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nv3 -> {OUT}/")
    print(f"  records: {len(roast):,} roast + {len(sel):,} csv = {len(train)+len(val):,}")
    print(f"  train {len(train):,} recs | {nt:,} tok ({mt/nt:.0%} loss) | val {len(val):,}")
    print(f"  roast loss-token share: {roast_loss/total_loss*100:.0f}%  (target {a.roast_frac:.0%})")
    print("  upload data/processed/sft_v3/ to Kaggle; train_tpu.py auto-detects train_mask.bin")


if __name__ == "__main__":
    main()
