"""Pack SFT v4_3 (FINAL) = distill + convo + calc + multi-turn -> data/processed/<out>/{train,val}.bin
+ _mask.bin for train_tpu.py. EVERYTHING we generated goes in AS-IS: all sources, no downsampling,
no ratio-meshing.

Blend (v4_3, the relevance fix = multi-turn):
  - distill ~35k : the savage flavor. real upvoted reddit comments are the ANSWERS; an LLM wrote
                   short first-person queries for them. one q per record (max humor diversity).
  - convo  ~24k  : the DEFAULT voice — chill Gen-Z manners, match-energy, deflections. 50 categories.
  - calc   ~15k  : calculator tool. math computed in code; <result> is a user turn (stays masked).
  - mt_wholesome ~3.4k : train.json restyle — warm, slightly longer multi-turn (festival/life vibes).
  - mt_banter   ~15k   : v2-taxonomy redone — one-liner multi-turn banter. THE relevance lever
                         (v2 champion was 99% multi-turn; v4_1 was 0% and regressed).

Per-turn template (matches the model's chat tokens):
  <|user|>u<|assistant|>a<|endoftext|>...   loss=1 on assistant tokens + the EOT, 0 elsewhere.
  Multi-turn: EVERY assistant turn gets loss (loss-dense), user/markers stay masked.
Safety nets: drop Devanagari (base model is romanized), length-cap single-turn answers, dedup
punchlines, gif tags (<gif>phrase</gif>) baked onto every available single-turn reply.

    .venv/bin/python scripts/build_sft_v4.py all sft_v4_3
"""

from __future__ import annotations

import json
import random
import re
import sys
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/processed/sft_v4"
TOK = Tokenizer.from_file(str(ROOT / "artifacts/tokenizer.json"))
USER, ASSISTANT, EOT = 2, 3, 0

DISTILL = [ROOT / "data/distill/gpt/distilled.jsonl", ROOT / "data/distill/deepseek/distilled.jsonl"]
CALC = [ROOT / "data/aux/calc/gpt/generated.jsonl", ROOT / "data/aux/calc/deepseek/generated.jsonl"]
CONVO = sorted((ROOT / "data/aux/convo").glob("[0-9]*/generated.jsonl"))   # 50 NN-slug category folders only
# multi-turn (convo_mt) — EXPLICIT paths so test artifacts (v2_redone/generated.jsonl, variant_a/b) are excluded
MT_WHOLESOME = [ROOT / "data/distill/v4_multi_turn_distill/gpt/generated.jsonl",
                ROOT / "data/distill/v4_multi_turn_distill/deepseek/generated.jsonl"]
MT_BANTER = [ROOT / "data/distill/v4_multi_turn_distill/v2_redone/gpt/generated.jsonl",
             ROOT / "data/distill/v4_multi_turn_distill/v2_redone/deepseek/generated.jsonl"]

DISTILL_N = None       # None = use ALL usable distill (~35k from upvotes>50); int to cap
MAXLEN_A = 240         # drop assistant replies longer than this (keep it punchy)
VAL_N = 1500
SEED = 1337
# gif policy: bake EVERY LLM-added <gif> tag, no downsampling (user wants all of them).

# CLI override: build_sft_v4.py [distill_n | all] [out_subdir]   e.g. `... 8000 sft_v4_2`
if len(sys.argv) > 1 and sys.argv[1].lower() not in ("all", "none", "0"):
    DISTILL_N = int(sys.argv[1])
if len(sys.argv) > 2:
    OUT = ROOT / "data/processed" / sys.argv[2]

DEV = re.compile(r"[ऀ-ॿ]")
_norm = lambda s: re.sub(r"\s+", " ", s.strip().lower())


def load_jsonl(p):
    return [json.loads(l) for l in p.open(encoding="utf-8") if l.strip()] if p.exists() else []


def qa_records(paths, seen):
    """{q:[...], a, gif?} -> [{'user','a','gif'?}], dedup by punchline, drop dev/empty/long."""
    out = []
    for p in paths:
        for r in load_jsonl(p):
            a = (r.get("a") or "").strip()
            qs = [q for q in (r.get("q") or []) if isinstance(q, str) and q.strip()]
            if not a or not qs or len(a) > MAXLEN_A:
                continue
            if DEV.search(a) or any(DEV.search(q) for q in qs):
                continue
            if a.count("“") != a.count("”"):   # unbalanced curly quote => mid-gen truncation (rate-limit cutoff)
                continue
            k = _norm(a)
            if k in seen:
                continue
            seen.add(k)
            rec = {"user": random.choice(qs).strip(), "a": a}
            if r.get("gif"):
                rec["gif"] = r["gif"].strip()
            out.append(rec)
    return out


def calc_records(paths):
    out = []
    for p in paths:
        for r in load_jsonl(p):
            c = r.get("conversation")
            if not c or len(c) < 2:
                continue
            if any(DEV.search(m.get("content", "")) for m in c):
                continue
            out.append({"conversation": c})
    return out


def convo_mt_records(paths):
    """Multi-turn {kind:convo_mt, conversation:[{role,content}...]} -> validated convo records.
    Keep EVERY turn (to_tokens masks loss=1 on ALL assistant turns, not just the last). Drop only
    structurally broken / empty / devanagari / not-user-start / not-assistant-end convos."""
    out = []
    for p in paths:
        for r in load_jsonl(p):
            c = r.get("conversation")
            if not isinstance(c, list) or len(c) < 2:
                continue
            if any(not isinstance(m.get("content"), str) or not m["content"].strip() for m in c):
                continue
            if any(m.get("role") not in ("user", "assistant") for m in c):
                continue
            if c[0]["role"] != "user" or c[-1]["role"] != "assistant":
                continue
            if any(DEV.search(m["content"]) for m in c):
                continue
            out.append({"conversation": c})
    return out


def to_tokens(rec):
    if "conversation" in rec:
        msgs = rec["conversation"]
    else:
        a = rec["a"] + (f" <gif>{rec['gif']}</gif>" if rec.get("_gif") else "")
        msgs = [{"role": "user", "content": rec["user"]}, {"role": "assistant", "content": a}]
    toks, mask = [], []
    for m in msgs:
        ids = TOK.encode(m["content"]).ids
        if m["role"] == "user":
            toks += [USER, *ids]; mask += [0] * (1 + len(ids))
        else:
            toks += [ASSISTANT, *ids, EOT]; mask += [0] + [1] * len(ids) + [1]
    return toks, mask


def main():
    random.seed(SEED)
    seen = set()
    distill = qa_records(DISTILL, seen)
    random.shuffle(distill)
    if DISTILL_N:
        distill = distill[:DISTILL_N]
    convo = qa_records(CONVO, seen)
    calc = calc_records(CALC)
    mt_wholesome = convo_mt_records(MT_WHOLESOME)   # train.json restyle: warm, longer, festival/life
    mt_banter = convo_mt_records(MT_BANTER)         # v2-taxonomy redone: one-liner banter, the relevance fix

    # gif: bake EVERY LLM-added <gif> tag (no downsampling) — skip only if the phrase has devanagari.
    qa = distill + convo
    for r in qa:
        g = r.get("gif")
        if g and not DEV.search(g):
            r["_gif"] = True
    n_gif = sum(1 for r in qa if r.get("_gif"))

    # EVERYTHING goes in as-is — all sources, no downsampling, no ratio-meshing.
    recs = distill + convo + calc + mt_wholesome + mt_banter
    random.shuffle(recs)
    print(f"distill {len(distill):,} | convo {len(convo):,} | calc {len(calc):,} | "
          f"mt_wholesome {len(mt_wholesome):,} | mt_banter {len(mt_banter):,} | total {len(recs):,}")
    print(f"gif tags on {n_gif:,}/{len(recs):,} = {n_gif/len(recs):.0%} (ALL available baked in)")

    OUT.mkdir(parents=True, exist_ok=True)
    val, train = recs[:VAL_N], recs[VAL_N:]

    def pack(rows, stem):
        toks, mask = [], []
        for r in rows:
            t, m = to_tokens(r)
            toks += t; mask += m
        np.array(toks, dtype=np.uint16).tofile(OUT / f"{stem}.bin")
        np.array(mask, dtype=np.uint8).tofile(OUT / f"{stem}_mask.bin")
        return len(toks), sum(mask)

    nt, mt = pack(train, "train")
    nv, mv = pack(val, "val")
    (OUT / "meta.json").write_text(json.dumps({
        "multi_turn": True, "loss_masked": True,
        "template": "<|user|>u<|assistant|>a<|endoftext|>... (per turn)",
        "blend": {"distill": len(distill), "convo": len(convo), "calc": len(calc),
                  "mt_wholesome": len(mt_wholesome), "mt_banter": len(mt_banter)},
        "gif_frac": round(n_gif / len(recs), 3),
        "train_conversations": len(train), "val_conversations": len(val),
        "train_tokens": nt, "train_loss_tokens": mt, "val_tokens": nv,
        "distill_used": len(distill), "distill_cap": DISTILL_N, "maxlen_a": MAXLEN_A, "seed": SEED,
    }, indent=2))
    print(f"train: {len(train):,} convos, {nt:,} tok ({mt/nt:.0%} get loss) | val: {len(val):,} convos, {nv:,} tok")
    print(f"-> {OUT}/  (upload to Kaggle; train_tpu.py auto-detects train_mask.bin -> response-only loss)")


if __name__ == "__main__":
    main()
