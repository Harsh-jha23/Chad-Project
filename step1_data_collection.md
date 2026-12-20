# Step 1 — Data Collection & Cleaning

**Goal:** build one clean, single-language (romanized **Hinglish / Indian-English**) pretraining
corpus for a small from-scratch transformer.

**Result:** **~4.13B clean tokens** · 128.9M docs · 46 shards · 21 GB · uniform format
`{"text": "...", "source": "..."}` at `data/processed/pretrain/`.

---

## 1. Where the data came from

| Source | What | Tokens | Share |
|---|---|---|---|
| **Reddit** (214 Indian subreddits, torrent dumps) | real comments | ~3.98B | **~96%** |
| **HF — `diwank/hinglish-dump`** (`hindi_romanized_dump`) | romanized-Hindi sentences | ~102M | ~2.5% |
| **HF/Kaggle datasets** (user-provided, 7 files) | synthetic chat + instruction + tweets | ~66M | ~1.5% |
| HF — `diwank` (`hinge`, `hinglish_norm`) | small Hinglish sets | ~0.15M | <0.1% |

**Parked / excluded (not in this corpus):**
- **WhatsApp** (106 chats, ~80K tokens) — personal, needs its own cleanup → saved for **SFT** (the model's *voice*).
- **YouTube** transcripts — were Devanagari → will be redone via LLM transliteration for **SFT**.
- Rejected: HF `ujs/hinglish` (7.75 GB but it's **audio/ASR**, not text); 7 LLM-generated "war-essay" `.txt` files (junk).

---

## 2. Reddit collection — from torrent (the exact process)

Reddit has no usable API for bulk, so we pulled from the **Pushshift dumps** (Watchful1's
**per-subreddit** Academic Torrent, hash `3e3f64dee22dc304cdd2546254ca1f8e8ae542b4`).

**Key idea:** these dumps come two ways — *by month* (`RC_2024-01.zst`, all of Reddit mixed) or
**by subreddit** (`india_comments.zst`, one community per file). We used the **per-subreddit** one
so we could grab only Indian communities, not 4 TB of everything.

**Steps:**
1. `curl` the `.torrent` **metadata** file (a small catalog, not the data) and parse it (**bencode**)
   to list all **79,955** subreddit files — *without downloading anything*.
2. Filter file names for Indian subreddits (curated 200 + 14 recovered later).
3. **Selective download** with `aria2c --select-file=<indices>` → pulls *only* the Indian `.zst`
   files. (Critical flag: `--file-allocation=none`, else aria2 preallocates the whole torrent size.)
4. **Decompress** each `.zst` — Pushshift uses long-distance zstd, so it needs
   `zstandard.ZstdDecompressor(max_window_size=2**31)` (a normal decompressor errors out).
5. Stream the newline-delimited JSON, take each comment's `body`, clean, keep.

Reusable runbook: `docs/pulling_reddit_community_data.md`.

---

## 3. HuggingFace / Kaggle collection

- **`diwank/hinglish-dump`** → downloaded `hindi_romanized_dump/data.h5` (579 MB, pandas HDFStore);
  the `target_hinglish` column = **10.25M rows → 6.39M clean unique lines → ~102M tokens**.
- **User dump** (`data/raw_data_hf_kaggle/`, ~256 MB, 7 files): `hinglish_conversations.csv`
  (1M chat pairs), 2 instruction parquets, an Alpaca JSONL, an EN↔Hinglish parallel corpus, real
  tweets → **~66M tokens** total.

---

## 4. Cleaning pipeline

Every doc passed through the same filter (`clean_pretrain_doc` in `src/v3gpt/data/text.py`).
**Strip** (fix the text), then **drop** (remove the whole doc), then **dedup**.

**Strip — normalize & remove junk markup:**
- HTML-entity unescape (`&#32;`→space, `&quot;`→`"`, `&#x200b;`→zero-width)
- placeholder tokens `<|url|>` `<|phonenumber|>` `<|email|>`
- HTML tags (`<br>`, `<b>` …)
- citation / removed markers (`[1]`, `[citation needed]`, `[removed]`)
- underscore media tags (`___ IMAGE ___`) — *keeping* real code like `__init__`
- Reddit `u/username` refs (kept `r/subreddit` — it's topical)
- Reddit `>` quote lines
- degenerate char runs (`aaaaaaaa` → `aaa`)
- Unicode NFC + strip invisible/zero-width marks + collapse whitespace

**Drop — remove whole docs:**
- **non-Latin scripts** — Tamil, Malayalam, Kannada, Telugu, Devanagari, Cyrillic, CJK, etc.
  (keeps only English + romanized Hinglish). *Verified 0% non-Latin remains.*
- **mod/bot boilerplate** — "your post has been removed", "I am a bot", megathread redirects, etc.
- **too short** (<12 chars) and **symbol-spam** (<40% letters)
- bot authors + `[removed]`/`[deleted]` (dropped at ingestion)

**Dedup — exact duplicates (Bloom filter, see §5):** removed 6.48M identical copies.

**Result of cleaning:** 129.4M docs / 4.196B tokens → kept **119.5M / 3.806B** (200 subs),
then **+9.4M / +328M** from the 14 recovered subs = **~4.13B clean tokens**.
Drops: `duplicate 6.48M` + `non-Latin/boilerplate/short/symbol 3.38M`. (Audited: dropped docs were
all genuine junk — regional scripts, mod spam, quote-only, number pastes.)

---

## 5. Bloom filter (exact-duplicate dedup)

In 129M comments the *identical* text repeats constantly (`"lol"` ~500K times, bot messages
thousands of times). We keep **one copy of each unique text** and drop the carbon copies.

A normal `set()` of 100M+ texts ≈ ~6 GB RAM. A **Bloom filter** does the same "have I seen this
exact string before?" check in a **fixed ~170 MB**:
- a big array of bits, all 0;
- hash the **whole** text → a few bit positions → set them to 1;
- a new text whose bits are **all already 1** = "seen before" → drop it.

It works on the **entire exact string** (not words or meaning), so *"river bank"* and *"bank"*
hash to unrelated positions and both survive. Trade-off: ~1% false positives (rare **random**
collisions, never similarity-based) → ~1% of uniques dropped, which is nothing on 4B tokens.

---

## 6. Final state

- `data/processed/pretrain/` — **clean canonical corpus** (4.13B tokens, 46 shards)
- `data/processed/pretrain_raw/` — uncleaned backup (deletable)
- `data/raw/reddit_dumps/` + `reddit_dumps_extra/` — 214 source `.zst` dumps (re-derivable)

**Next:** Step 2 — train a byte-level BPE tokenizer on this corpus.
