# 03 — Pretraining Data Collection

**Scope:** the from-scratch *pretraining* corpus for v3GPT (the ~99M-param Hinglish transformer).
This is the unsupervised next-token-prediction fodder, NOT the SFT/persona data — for the
persona corpus, distillation, and the WhatsApp/Instagram/YouTube SFT verdicts see
[`docs/04-sft-data-and-distillation/`](../04-sft-data-and-distillation/).

---

## Goal

Build **one** clean, **single-language** corpus of **romanized Hinglish / Indian-English** big
enough to pretrain a small transformer from scratch. Single-language and single-format are the
hard constraints:

- **Single language** — Latin-script romanized Hinglish + English only. Every Devanagari /
  Tamil / Malayalam / Kannada / Telugu / Bengali / Cyrillic / CJK document is dropped. A small
  model has no budget to waste learning two scripts; mixing scripts would also force the
  tokenizer to spend vocab on glyphs the model will never generate.
- **Single uniform format** — every document is `{"text": "...", "source": "..."}`, one JSON
  object per line, sharded at ~500 MB. `source` is retained (e.g. `reddit_india`) so specific
  subreddits can be up-weighted at training time for the target "unhinged Indian bro" vibe.

### Why Hinglish is low-resource

There is no off-the-shelf multi-billion-token romanized-Hinglish pretraining set. The big web
crawls (C4, The Pile, RedPajama, FineWeb) are overwhelmingly English; Indian-language corpora
(AI4Bharat etc.) are in *native scripts* (Devanagari Hindi, Tamil, etc.), which is the wrong
modality — Indians chat online in **romanized** Hindi, not Devanagari. The HuggingFace
Hinglish datasets are tiny (hundreds of thousands of lines) or mislabeled (one "hinglish"
set is 7.75 GB of **audio/ASR**, not text). So the corpus had to be *manufactured*: the only
place with billions of tokens of real, casual, romanized Hinglish is **Indian Reddit**, pulled
in bulk from the Pushshift archive torrents. Everything else is a small top-up.

---

## Headline result

| | |
|---|---|
| **Clean tokens** | **~4.13B** |
| Documents | 128.9M |
| Shards | 46 (`shard_0000.jsonl` … `shard_0045.jsonl`, ~500 MB each) |
| On-disk size | 21 GB |
| Format | `{"text": "...", "source": "..."}` (NDJSON) |
| Location | `data/processed/pretrain/` |

> Naming note: the canonical clean corpus now lives at `data/processed/pretrain/`. The build
> scripts originally wrote raw to `pretrain/` and cleaned to `pretrain_clean/`; the cleaned
> output became the canonical `pretrain/` (the uncleaned backup is `pretrain_raw/`,
> deletable). The 46 shards above are the **clean** ones.

---

## Source table (exact)

| Source | What | Tokens | Share |
|---|---|---:|---:|
| **Reddit** — 214 Indian subreddits, Pushshift per-subreddit torrent dumps | real comments | **~3.98B** | **~96%** |
| **HF `diwank/hinglish-dump`** — `hindi_romanized_dump` (`data.h5`, 579 MB, `target_hinglish` col) | romanized-Hindi sentences | ~102M | ~2.5% |
| **HF/Kaggle user dump** — `data/raw_data_hf_kaggle/`, ~256 MB, 7 files | synthetic chat + instruction + parallel + tweets | ~66M | ~1.5% |
| **HF `diwank` small sets** — `hinge`, `hinglish_norm` | small Hinglish sets | ~0.15M | <0.1% |
| | | **~4.13B** | **100%** |

**Reddit (the 96%)** — 214 Indian subreddits total: 200 curated + 14 recovered later (JEE/NEET
coaching subs, regional meme subs). Pulled by selectively downloading per-subreddit `.zst` files
from the Watchful1/Pushshift Academic Torrent. Full process in
[`reddit-torrent-pipeline.md`](./reddit-torrent-pipeline.md).

**HF `diwank/hinglish-dump` (the ~2.5%)** — downloaded `hindi_romanized_dump/data.h5` (579 MB
pandas HDFStore). The `target_hinglish` column held **10.25M rows → 6.39M clean unique lines →
~102M tokens** after dedup + cleaning.

**HF/Kaggle user dump (the ~1.5%)** — `data/raw_data_hf_kaggle/` (~256 MB, 7 files):
`hinglish_conversations.csv` (~1M chat pairs, 185 MB), two instruction parquets, an Alpaca-style
JSONL (`hinglish_upload_v1.json`), an EN↔Hinglish parallel corpus
(`hinglish_english_parallel_corpus.csv`), and real tweets. Together **~66M tokens**.

> **Cross-ref (later reuse for SFT).** Two of these files — `hinglish_conversations.csv` and the
> instruction JSON (`train.json`) — were *also* reused **downstream as SFT sources** (restyled into
> the chad voice, e.g. the `train.json` multi-turn "wholesome" restyle in `scripts/build_sft_v4.py`),
> independent of their use here as raw pretraining text. Details in
> [`docs/04-sft-data-and-distillation/`](../04-sft-data-and-distillation/).

---

## Cleaning math (summary)

Full mechanics in [`cleaning-and-dedup.md`](./cleaning-and-dedup.md). The end-to-end accounting:

```
   129.4M docs / 4.196B tokens     (everything assembled, pre-clean)
 →   kept 119.5M / 3.806B          first 200 curated subs, after clean + dedup
 → + recovered  9.4M / +328M       the 14 recovered subs (same pipeline)
 ─────────────────────────────────
 = ~128.9M docs / ~4.13B clean tokens

   Drops: duplicate (Bloom)                       6.48M docs
          non-Latin / boilerplate / short / symbol 3.38M docs
```

Every document — Reddit and non-Reddit alike — passed through the identical
`clean_pretrain_doc` filter (`src/v3gpt/data/text.py`): **strip** markup/noise → **drop**
non-Latin / mod-bot / too-short / symbol-spam docs → **dedup** with a fixed-memory Bloom filter.
An audit of the dropped documents confirmed they were genuine junk (regional-script text, mod
copypasta, quote-only comments, number/symbol pastes) — no real Hinglish was lost.

---

## Files in this directory

| File | Covers |
|---|---|
| `README.md` (this file) | goal, headline result, source table, cleaning math |
| [`reddit-torrent-pipeline.md`](./reddit-torrent-pipeline.md) | the exact Reddit-from-torrent process: bencode catalog parse, name-filter, `aria2c` selective download, long-distance zstd, the piece-spillover gotcha, PullPush fallback |
| [`cleaning-and-dedup.md`](./cleaning-and-dedup.md) | the `clean_pretrain_doc` strip/drop/dedup pipeline + the Bloom filter |
| [`parked-and-rejected-sources.md`](./parked-and-rejected-sources.md) | WhatsApp / Instagram / YouTube (parked for SFT) and the hard-rejected sources, with the *why* for each |

### Key code (relative to repo root)

- `src/v3gpt/data/text.py` — `clean_pretrain_doc`, `is_latin`, `is_boilerplate`, `deep_clean`, `normalize`
- `src/v3gpt/data/reddit_dumps.py` — `read_lines_zst`, `iter_comments` (long-distance zstd stream)
- `src/v3gpt/data/reddit.py` — `clean_comment`, `scrape_subreddit` (PullPush live scrape)
- `scripts/process_reddit_dumps.py` — decompress 200 curated subs → `reddit.jsonl`
- `scripts/process_extra_subs.py` — clean the 14 recovered subs, append as new shards
- `scripts/build_pretrain_corpus.py` — unify all sources into one sharded corpus
- `scripts/clean_corpus.py` — second-pass deep clean + Bloom dedup
- `scripts/select_download.py`, `scripts/discover_subs.py`, `scripts/scrape_reddit.py` — catalog parse / discovery / live fallback
- `data/INDIA_subreddits_found.txt` — the 200 curated subreddit names (with dump sizes)
- `docs/pulling_reddit_community_data.md` — the reusable, source-agnostic runbook
