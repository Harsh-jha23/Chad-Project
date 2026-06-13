# Parked & Rejected Sources

Sources that were considered for the **pretraining** corpus but did **not** end up in it. Two
buckets: **parked** (kept for SFT/persona, not pretraining) and **hard-rejected** (junk or wrong
modality). None of these contribute to the ~4.13B-token pretraining corpus.

> The detailed SFT-source verdicts (whether WhatsApp/Instagram/YouTube are usable for the
> persona model, and how) live in [`docs/04-sft-data-and-distillation/`](../04-sft-data-and-distillation/).
> This page only records **why each was kept out of pretraining**.

---

## Parked for SFT (not pretraining)

### WhatsApp — `scripts/prepare_whatsapp.py`

- **What:** the author's personal WhatsApp export — **106 chats, ~80K tokens**. Cleaned into
  `data/processed/whatsapp.jsonl`, one conversation per line:
  `{"name", "is_group", "messages": [{"sender", "text", "is_me"}, …]}`. `prepare_whatsapp.py`
  auto-detects the "you" sender (`detect_self`) and tags each message `is_me`; the printed report
  is aggregate counts only (no message content).
- **Why parked, not pretrained:** at ~80K tokens it is statistically invisible against 4.13B
  pretraining tokens — it would do nothing for next-token learning. Its value is the **author's
  own voice** (the `is_me` turns), which is exactly what SFT/persona needs. So it is saved for SFT.
- **Build-time note:** `build_pretrain_corpus.py` *can* flatten WhatsApp into pretraining docs
  (`gen_whatsapp`), but the second-pass `clean_corpus.py` explicitly **excludes** `source ==
  "whatsapp"` (`drop["whatsapp_excluded"]`). So no WhatsApp text reaches the final clean shards.

### Instagram — `scripts/analyze_instagram.py`

- **What:** **two** Instagram DM exports were fully analyzed (not just imported — classified
  message-by-message into a sober relevance report under
  `data/processed/instagram_analysis{,_v2}/`):
  - **Export v1:** 107 threads, 146,546 total messages; 119,186 text msgs (81.3%); owner
    `_coxf._xd`; ~100% romanized; but ~98% of activity is **2018–2019 (teen era)**, median text
    length **10 chars**, 38.6% one-word.
  - **Export v2 (`Arjun Verma` — the author's own account):** 175 threads, 108,656 total
    messages; 84,734 text msgs (78.0%); median length **16 chars**; activity spread 2018→2026.
- **Why parked, not pretrained — and flagged low-value even for SFT:** the texts are **extremely
  short** (median 10–16 chars, ~22–39% one-word) — almost no multi-token linguistic signal, and
  far too little volume to matter for pretraining. The relevance analysis judged it **low
  relevance for the "chad" persona**, and v2 (the author's own account) carries **safety
  landmines** (teen-era content and sensitive topics) that make raw use risky. Conclusion:
  Instagram is **SFT-only at most, seed/eyeball material — never raw pretraining**. Full verdict
  in the SFT-data docs.

### YouTube transcripts

- **What:** transcripts pulled for Indian creators/podcasts.
- **Why rejected for *this* corpus:** they came out as **Devanagari**, which the non-Latin drop
  (`is_latin`, see [`cleaning-and-dedup.md`](./cleaning-and-dedup.md)) would discard wholesale —
  wrong script for a romanized-Hinglish corpus.
- **Parked plan:** redo via **LLM transliteration** (Devanagari → romanized Hinglish) and use for
  **SFT**, not pretraining.

---

## Hard-rejected (junk / wrong modality)

### HF `ujs/hinglish` — 7.75 GB but it's audio, not text

Looked promising by name and size (**7.75 GB**), but on inspection it is an **audio / ASR**
dataset (speech + transcripts), **not bulk text**. Wrong modality for a text pretraining corpus —
rejected outright.

### 7 LLM-generated "war-essay" `.txt` files

Seven `.txt` files of **LLM-generated long-form "war essay" prose** — formal, repetitive,
synthetic, and nothing like casual romanized Hinglish. Pure junk for the target distribution —
rejected.

### NSFW / wrong-language Reddit subs (filtered, not ingested)

Not a "source" so much as a contaminant the torrent's **piece spillover** dragged in (see
[`reddit-torrent-pipeline.md`](./reddit-torrent-pipeline.md)): NSFW subs and regional-language
subs (`r/Kerala`=Malayalam, Tamil subs) that sat next to wanted files on disk. These are excluded
**by name** before conversion (`_NSFW` regex in `process_reddit_dumps.py`) and, for any
wrong-language text that slips through, by the **non-Latin drop** in `clean_pretrain_doc`.

---

## Summary

| Source | Decision | Reason |
|---|---|---|
| WhatsApp (106 chats, ~80K tok) | **Parked → SFT** | too small for pretraining; valuable as the author's *voice* |
| Instagram (2 exports: 107 thr/146.5K msg; 175 thr/108.7K msg) | **Parked → SFT (seed only)** | ultra-short texts, low persona relevance, v2 safety landmines |
| YouTube transcripts | **Parked → SFT** | were Devanagari; redo via LLM transliteration |
| HF `ujs/hinglish` (7.75 GB) | **Rejected** | audio/ASR, not text |
| 7 LLM "war-essay" `.txt` | **Rejected** | synthetic formal junk, off-distribution |
| NSFW / wrong-language Reddit subs | **Filtered out** | piece-spillover contaminants; name-filter + non-Latin drop |
