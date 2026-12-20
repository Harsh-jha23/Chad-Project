# Continued-Pretraining (CPT) plan — PARKED for v2/v3

> Status: **parked.** Decided to finish v1 (SFT + DPO + tools on current base) first.
> Revisit when making the base smarter, or instead train a bigger model from scratch.

## Goal
Make the base less of a "dumb Reddit commenter" — give it **common sense + basic
coherence + a bit of India grounding** so outputs are logical, not thread-fragments.
NOT trying to teach Python or deep facts. **Hinglish + chad persona stays the focus**
and lives in SFT, not the base — so a smarter base only helps the persona, never threatens it.

## The core insight: it's DATA QUALITY, not quantity
Base is 96% Reddit → fluent at *how redditors talk*, knows nothing. **More Reddit = more
fluently brain-dead.** SmolLM-135M's trick wasn't 600B tokens, it was 600B of *textbook-
quality* data (Cosmopedia synthetic textbooks + FineWeb-Edu classifier-filtered web).
So CPT must **swap the data class**, not add more of the same.

## Data mix (~8–12B tokens for a ~12h TPU run)
- **~40% FineWeb-Edu** — educational web; coherence + common sense (the workhorse).
- **~20% Cosmopedia** — synthetic textbooks; dense clean knowledge.
- **~5–10% India Wikipedia** — English WP India articles (history/cricket/bollywood/etc).
  Grounds "what India is." Keep small — WP is dry.
- **~30% Hinglish Reddit replay** — **LOAD-BEARING.** English-heavy CPT will drift the
  model to formal English and make it forget Hinglish. Replay keeps Hinglish alive; SFT
  re-anchors the chad voice on top.

## Tokenizer: DO NOT touch it
Byte-level BPE → **no "new words" problem** (verified: unseen science words, gibberish,
emoji all encode + round-trip with zero `<unk>`). *Updating* it is what breaks things
(embedding resize → random rows → checkpoint mismatch → partial retrain). Keep
`artifacts/tokenizer.json` as-is. Only cost: ~2× token tax on dense English (2.0 vs 1.0
tok/word) — a tax, not a wall. Budget for it.

## Training
Warm-start the current base (`warm_start=True` in train_tpu.py: weights only, fresh
optimizer + cosine, iter 0), lower LR, fresh short cosine on the new mix.

## Honest ceiling
99M at ~40 tok/param (4B/99M) vs SmolLM ~4400. Even +12B tokens → ~160 tok/param, still
~40× below SmolLM. Realistic win: **less fragmented, more coherent, some India grounding,
fewer non-sequiturs.** NOT reasoning or reliable facts — 99M has a hard ceiling.

## Parallel-compute idea (3 problems → 3 idle resources)
- TPU → CPT (knowledge) ·  GPU → SFT recipe ·  LLM pipelines → v2 conversational data.

## Alternative to consider for v2/v3
Instead of CPT on the 99M, **train a bigger model from scratch** with more params + more &
better data (Edu mix from the start + Hinglish). May beat patching the current base. TBD.
