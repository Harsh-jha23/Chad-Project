# Data provenance

Where every piece of Chad's training data came from, so it can be rebuilt from scratch. The raw dumps and big intermediate files were deleted locally after the cleaned corpus was backed up to HuggingFace (`vermarjun/chad-pretrain`). This doc plus the saved subreddit list is enough to fetch it all again.

## Pretraining corpus (about 4.13B tokens, romanized Hinglish)

Sources:
- **Reddit, about 96 percent.** 200 Indian subreddits from the public Pushshift per subreddit torrent (Watchful1, hash `3e3f64dee22dc304cdd2546254ca1f8e8ae542b4`). The exact subreddits, with their dump sizes, are saved in `reddit_subreddits.txt` next to this file. The roast subreddits used for persona mining are in `persona_roast_subreddits.txt`. Torrent file indices are in `reddit_torrent_indices.txt`.
- **Hugging Face `diwank/hinglish-dump`** (`hindi_romanized_dump`), about 2.5 percent. The `target_hinglish` column, around 6.4M clean lines.
- **Public HF and Kaggle Hinglish sets** (chat pairs, instruction sets, tweets), about 1.5 percent. These 7 files are kept locally in `data/raw_data_hf_kaggle`.

Cleaning recipe (full detail in `03-data-collection/`):
- Strip html entities, markup, citation and removed markers, Reddit user refs, quote lines, repeated char runs, then Unicode NFC.
- Drop non Latin scripts (Tamil, Telugu, Devanagari and so on), bot and mod boilerplate, too short (under 12 chars), symbol spam (under 40 percent letters).
- Dedup exact duplicates with a Bloom filter (dropped about 6.5M copies).
- Result: about 129M docs in, about 4.13B clean tokens out, 46 shards.

Re-fetch: use the names in `reddit_subreddits.txt` with the torrent (select file by index) or a Pushshift mirror. Gotcha: aria2 `--select-file` piece spillover drags in adjacent non Indian subs (Bitcoin, Vitamix and so on showed up in the raw pull), so filter to the keep set BEFORE decompressing.

## SFT data (persona fine tuning)

Generated, not scraped. Two teacher LLMs: **gpt-5.4-mini** (via a codex proxy, reasoning effort none) and **DeepSeek v4-flash** (non thinking). Three ingredients:
- **distill**: real upvoted Reddit comments backtranslated into question plus answer pairs.
- **convo**: 50 category multi turn conversations.
- **calc**: calculator tool call conversations.

The generated conversations are on HF at `vermarjun/chad-sft` under `sources/`. Versions v1 to v4.3 are documented in `04-sft-data-and-distillation/`.

## DPO data

Preference pairs: prompts, then two candidate replies, then an LLM judge picks the winner (neutral and savage rubrics). On HF at `vermarjun/chad-dpo`.

## Private data (never used, never published)

WhatsApp and Instagram exports were parked for a personal voice experiment and never made it into any training set. They stay local only, in `data/WhatsappData` and `data/raw/instagram`.
