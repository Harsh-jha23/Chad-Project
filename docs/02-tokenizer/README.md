# 02 · Tokenizer — Overview

> Custom **byte-level BPE**, **32,000** vocab, **~4.31 chars/token** compression, trained locally
> on Apple Silicon (MPS / CPU) over a **~3 GB sample** of the cleaned ~16.5B-char Hinglish corpus.
> Single artifact: `artifacts/tokenizer.json` (2.2 MB).

This is the text→integer (and back) layer that sits between the raw Hinglish corpus and the model.
The model never sees characters; it sees a stream of token ids in `[0, 32000)`. This tokenizer is
**frozen** — vocab size fixes the model's embedding table (`n_vocab = 32000`), so it cannot change
without retraining the model.

---

## Headline numbers (all verified against the files)

| Property | Value | Source |
|---|---|---|
| Algorithm | Byte-level BPE (with digit-splitting) | `notebooks/06_tokenizer.ipynb` |
| Library | HuggingFace `tokenizers` (Rust) | `from tokenizers import ...` |
| Vocab size | **32,000** | `tokenizer.json` model.vocab |
| Base byte tokens | **256** (full byte alphabet, ids 5–260) | `ByteLevel.alphabet()` |
| Special tokens | **5** (ids 0–4) | `tokenizer.json` added_tokens |
| Merge rules | **31,739** (= 32000 − 256 − 5) | `tokenizer.json` model.merges |
| Compression | **4.31 chars/token** (sampled) | notebook cell [5/5] |
| Fertility | **1.319 tokens/word** | quality-check cell |
| Vocab utilization | **92.9%** | quality-check cell |
| Multi-digit number tokens | **0** (digit-split enforced) | quality-check cell |
| Train sample size | `MAX_TRAIN_CHARS = 3_000_000_000` (~3 GB) | notebook config |
| Training time | **159 s** (~2.6 min) | notebook training cell |
| Full corpus scanned | **128,910,871 docs**, **16,534,745,559 chars** | notebook cell [5/5] |
| Estimated corpus tokens | **~3.83B** (3,833,822,481 via chars/4.31) | notebook estimate |
| Actual packed tokens | **~4.00B** train.bin alone (4,001,020,617) | `data/processed/split/train.bin` |
| Token dtype | **uint16** (valid: 32000 < 65536) | all pack scripts |
| Artifact | `artifacts/tokenizer.json` (2,237,449 bytes ≈ 2.2 MB) | filesystem |

> **Note on the two token-count figures.** The notebook *estimates* ~3.83B tokens by dividing the
> exact char count by the sampled 4.31 chars/token. The *actual* packed `train.bin` (99% of corpus)
> is 4,001,020,617 tokens on its own; train+val+test sum to 4,041,472,101 tokens. The actual count
> is higher because (a) the real per-doc encoding plus one `<|endoftext|>` separator per document
> (128.9M extra EOT tokens) and (b) the true corpus-wide chars/token is ~4.09 (vs the 4.31 sampled).
> The "~4.13B-token corpus" figure quoted elsewhere in the project is the same ballpark, rounded up.

---

## What a tokenizer is, here

A function pair:

- **encode**: `str → list[int]` — split text into the longest known sub-word pieces, map each to an id.
- **decode**: `list[int] → str` — map ids back to byte pieces, concatenate, UTF-8 decode.

The model's job (next-token prediction) is defined entirely over this id space. Two properties matter:

1. **Lossless round-trip** — `decode(encode(s)) == s` for arbitrary input. Verified PASS in the
   notebook for Hinglish + emoji + numbers.
2. **Stable id assignment** — ids are frozen at training time and saved in `tokenizer.json`, so the
   same string always maps to the same ids across every pipeline stage (pretrain, SFT, inference).

---

## Why byte-level BPE (the design rationale)

From `notebooks/06_tokenizer.ipynb` design-choices cell:

- **Byte-level → zero out-of-vocab, ever.** The 256-byte alphabet is seeded as the initial
  alphabet (`initial_alphabet=ByteLevel.alphabet()`). Any conceivable input — emoji `💀`, stray
  Devanagari, code, control characters — is *just bytes*, and every byte is already a token. There
  is **no `<unk>`** (`unk_token=None`, `byte_fallback=false`, `fuse_unk=false`). This is critical for
  romanized Hinglish, which is orthographically chaotic (no spelling standard, heavy code-switching,
  emoji-laden), and for a "roast bot" that must reproduce slang and emoji verbatim.
- **BPE → common Hinglish words become single tokens.** Starting from bytes, the trainer
  iteratively merges the most frequent adjacent pair. High-frequency Hinglish strings collapse to one
  token: `bhai`, `Ġkya`, `Ġhai`, `Ġngl`, `Ġbased` all encode as single tokens (`Ġ` = leading space).
- **Language-agnostic.** No language-specific normalization, no dictionary. Just statistics over the
  actual corpus, so the merges *are* the dialect.
- **Digit-splitting (Llama / GPT-NeoX style).** A `Digits(individual_digits=true)` pre-tokenizer runs
  **before** byte-level, so every multi-digit number is split into single-digit tokens. Without it,
  BPE memorizes specific literals (`2021`, `10000`), wasting vocab and crippling arithmetic
  generalization. Verified: `2024` → `['2','0','2','4']`, and **0** multi-digit tokens remain in vocab.

---

## Why HuggingFace `tokenizers` (Rust)

The training is driven by the HuggingFace `tokenizers` library:

```python
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
tokenizer = Tokenizer(models.BPE(unk_token=None))
```

The merge-learning is implemented in Rust under the hood, which is why training the full 32k vocab
over a ~3 GB text sample finishes in **159 seconds** on a Mac. The same library loads the artifact
everywhere downstream (`Tokenizer.from_file("artifacts/tokenizer.json")` in `pack_train.py`,
`pack_sft.py`, `pack_sft_masked.py`, and notebook 07). The JSON format is also browser-loadable, which
keeps a single source of truth for any future web demo.

---

## Why 32k vocab (vs an 8k scaffold)

The project earlier used a small scaffold vocab (~8k) for architecture bring-up. 32k was chosen for
the real run because:

- **Better compression on Hinglish.** A larger vocab lets more whole-word Hinglish units become single
  tokens, dropping fertility to **1.319 tokens/word** — fewer tokens per document means more effective
  context per training step and cheaper inference.
- **High utilization, low waste.** Trained on ~3 GB of text, **92.9%** of the 32k vocab is actually
  exercised on held-out text, so the vocab isn't bloated with dead tokens.
- **Standard scale for a ~100M model.** 32k is the conventional vocab size for small decoder-only LMs
  (GPT-2 used ~50k; Llama uses 32k); it balances embedding-table cost against compression.
- **uint16-friendly.** 32000 < 65536, so every token id fits in **2 bytes** — the entire 4B-token
  corpus packs into a compact `uint16` `.bin` stream (8.0 GB for `train.bin`).

The vocab is now **locked**: changing it would change the model's input/output dimension and require
re-pretraining.

---

## Special tokens (exact ids)

There are **five** special tokens, occupying the lowest ids. Confirmed from `tokenizer.json`
`added_tokens` (all `special: true`, `normalized: false`):

| id | token | role |
|----|-------|------|
| 0 | `<|endoftext|>` | document/sequence boundary (EOT); also the "stop generating" signal |
| 1 | `<|pad|>` | padding (reserved; batching) |
| 2 | `<|user|>` | chat role marker — start of a user turn |
| 3 | `<|assistant|>` | chat role marker — start of an assistant (bot) turn |
| 4 | `<|system|>` | chat role marker — reserved, **defined but not used** in current SFT packs |

> **Yes, there is a 4th/5th special token.** The shared context mentioned 0–3; the artifact actually
> defines **`<|system|>` at id 4** as well. It is reserved — none of the SFT pack scripts emit it.

Because these are single, guaranteed-atomic ids, the chat template can be assembled by **token id**
(not by encoding the literal string `"<|user|>"`), which prevents the role markers from ever being
split or merged into surrounding text.

---

## Chat template (downstream)

The SFT/inference chat format (`scripts/pack_sft.py`, `meta.json`):

```
<|user|>{prompt}<|assistant|>{response}<|endoftext|>
```

Multi-turn (`scripts/pack_sft_masked.py`) simply repeats per turn:

```
<|user|>u1<|assistant|>a1<|endoftext|><|user|>u2<|assistant|>a2<|endoftext|>...
```

Role markers (`2`, `3`) and the EOT (`0`) are inserted as raw ids around the BPE-encoded content,
so the structure is exact regardless of what the user/assistant text contains.

> **The chat string is built by hand, not by the tokenizer.** `tokenizer.json`'s `post_processor`
> is **`null`** (verified) — `encode()` adds **no** automatic BOS/EOS/role markers. Every pack
> script and the browser worker assemble the turn structure manually: prepend the role-marker id
> (USER=2 / ASSISTANT=3), append the BPE ids of the raw content, append EOT=0. Confirmed in
> `scripts/build_sft_v4.py` (`USER, ASSISTANT, EOT = 2, 3, 0`; `toks += [USER, *ids]` /
> `[ASSISTANT, *ids, EOT]`). The reserved `<|system|>` (id 4) is **never emitted** by any pack
> script — single-system-less `<|user|>…<|assistant|>…<|endoftext|>` is the only template used.

> **Tool tags are ordinary BPE strings, NOT special tokens.** The calc/gif tool system writes
> `<calc>` / `<result>` / `<gif>…</gif>` as **plain text inside the assistant reply**, which is then
> BPE-encoded like any other content (`build_sft_v4.py` appends `" <gif>{phrase}</gif>"` to the
> reply string *before* `TOK.encode`). None of these tags are in `added_tokens`; no new vocab was
> added. They tokenize into several ordinary sub-word pieces (all `< >` `/` and the ASCII letters
> are base-byte / merge tokens), and the **max token id stays ≤ 31999** — the vocab is unchanged.

---

## Files

| File | What |
|---|---|
| `notebooks/06_tokenizer.ipynb` | Tokenizer training, validation, save |
| `artifacts/tokenizer.json` | The frozen tokenizer (vocab + 31,739 merges + 5 specials) |
| `src/v3gpt/tokenizer/__init__.py` | Package stub (docstring only — no code; training lives in the notebook) |
| `notebooks/07_split_and_pack.ipynb` | Train/val/test split + packs val/test/smoke bins |
| `scripts/pack_train.py` | Packs the full ~4.0B-token `train.bin` |
| `scripts/pack_sft.py` | Packs SFT v1 (unmasked, single-turn) |
| `scripts/pack_sft_masked.py` | Packs SFT v2 (loss-masked, multi-turn) |
| `data/processed/split/` | `train.bin`, `val.bin`, `test.bin`, `train_smoke.bin` + readable JSONL |

See [`bpe-internals.md`](./bpe-internals.md) for how the algorithm works and
[`stats-and-packing.md`](./stats-and-packing.md) for exact stats and the `.bin` packing format.
