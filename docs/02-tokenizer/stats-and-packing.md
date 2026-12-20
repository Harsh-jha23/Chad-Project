# 02 · Tokenizer — Stats & packing

Exact, verified numbers for the tokenizer and for how tokenized data is packed into the `.bin`
streams the training loop reads. Everything below was checked against the actual files
(`tokenizer.json`, the notebooks, the pack scripts, and the on-disk byte sizes).

---

## Tokenizer stats

| Stat | Value |
|---|---|
| Vocab size | **32,000** |
| Special tokens | 5 (ids 0–4) |
| Base byte tokens | 256 (ids 5–260) |
| Merge rules | 31,739 (ids 261–31999) |
| Compression (sampled) | **4.31 chars/token** |
| Fertility | 1.319 tokens/word |
| Vocab utilization (held-out) | 92.9% |
| Multi-digit number tokens | 0 |
| Lossless round-trip | PASS |
| Artifact size | 2,237,449 bytes (≈ 2.2 MB) |

### Special token ids (exact)

| id | token |
|----|-------|
| 0 | `<|endoftext|>` |
| 1 | `<|pad|>` |
| 2 | `<|user|>` |
| 3 | `<|assistant|>` |
| 4 | `<|system|>` (reserved, unused by pack scripts) |

---

## Compression ratio and what it implies

Measured in notebook 06 cell [5/5] over a large in-memory sample:

```
compression: 4.31 chars/token
```

Combined with the exact full-corpus scan:

```
corpus: 128,910,871 docs, 16,534,745,559 chars  →  ~3.83B tokens (3,833,822,481)
```

So the cleaned Hinglish corpus is **~16.53 billion characters** of text, which at 4.31 chars/token
*estimates* to **~3.83B tokens**.

**The actual packed count is higher** — see the packing section. The true corpus-wide chars/token,
back-computed from the real packed totals, is **~4.09** (the 4.31 figure comes from a sample, and the
real pack also inserts one `<|endoftext|>` per document):

```
16,534,745,559 chars / 4,041,472,101 packed tokens ≈ 4.09 chars/token (whole-corpus, incl. EOT)
16,534,745,559 chars / 3,912,561,230 content tokens ≈ 4.23 chars/token (excl. the 128.9M EOTs)
```

This is the source of the "~4.13B-token corpus" headline used elsewhere — same magnitude, rounded.

---

## Token dtype: uint16

Every `.bin` stream is **`numpy.uint16`** (2 bytes/token). Valid because the max id is `31999 < 65536`.
This halves disk vs int32 and lets the entire ~4B-token corpus live in an 8.0 GB file. To recover the
token count from any `.bin`: **`tokens = bytes / 2`**.

The SFT loss-mask streams are a separate **`numpy.uint8`** file (1 byte/token, value 0 or 1) — see below.

---

## Pretrain packing — `data/processed/split/`

### Split rule (stratified, reproducible)

From `notebooks/07_split_and_pack.ipynb` and mirrored in `scripts/pack_train.py`. Each doc is hashed
`crc32(source + "\x00" + text) / 0xFFFFFFFF` → a uniform value in `[0,1)`:

```python
r < 0.005             → val      (VAL_FRAC  = 0.005)
r < 0.010             → test     (TEST_FRAC = 0.005)
else                  → train    (the 99% complement)
```

Properties: **deterministic** (same doc → same split always), **uniform/random** (not biased to
oldest/newest docs), and **stratified by source** (every subreddit/HF set lands ~99/0.5/0.5 on its
own — verified: `reddit_india` 99.00/0.50/0.50, etc.).

### Document boundaries

Each document is encoded then followed by a single **`<|endoftext|>` (id 0)** separator, producing
one long contiguous token stream per split. There is no padding and no fixed sequence length in the
file — the training loop slices fixed-length windows out of the flat stream.

### Split totals (docs)

| Split | Docs | Share |
|---|---|---|
| train | 127,622,672 | 99.00% |
| val | 643,922 | 0.50% |
| test | 644,277 | 0.50% |
| **total** | **128,910,871** | 100% |

### Packed `.bin` files (verified by on-disk byte size)

| File | Bytes | Tokens (bytes/2) | Notes |
|---|---|---|---|
| `train.bin` | 8,002,041,234 | **4,001,020,617** (~4.00B) | full train split; packed by `scripts/pack_train.py` (~25 min, multi-core) |
| `val.bin` | 40,434,472 | **20,217,236** (~20.2M) | held-out validation |
| `test.bin` | 40,468,496 | **20,234,248** (~20.2M) | held-out test |
| `train_smoke.bin` | 91,913,242 | **45,956,621** (~46.0M) | first ~1M train docs; Mac smoke-test slice |
| **train+val+test** | — | **4,041,472,101** (~4.04B) | total content+EOT tokens in the corpus |

Readable companions in the same dir: `val.jsonl` (111,743,781 B), `test.jsonl` (111,863,347 B),
`train_sample.jsonl` (1,330,306 B) — the actual held-out documents, openable for inspection.

> `val.bin`/`test.bin`/`train_smoke.bin` are written by **notebook 07** (single-pass, single-core).
> The heavy full `train.bin` is written separately by **`scripts/pack_train.py`** (all-core, ~25 min)
> using the *same* crc32 split rule, so it is exactly the 99% complement of val/test.

---

## SFT packing (the chat-format binaries)

Three SFT pack variants exist. All assemble the chat template **by token id** (USER=2, ASSISTANT=3,
EOT=0) so role markers are guaranteed single, atomic tokens, then write a flat `uint16` stream
byte-identical in format to `train.bin` (so the TPU trainer reads it with zero changes). All shuffle
with `random.seed(1337)` and hold out `VAL_N = 1500` examples.

### v1 — `scripts/pack_sft.py` → `data/processed/sft_v1/` (unmasked, single-turn)

Template: `<|user|>{prompt}<|assistant|>{response}<|endoftext|>`. **No loss mask** — the model trains
on the whole sequence (the deliberately-lazy v1). Source: `upvotes_greater_than_25/merged.jsonl`.

```
train_examples 132,717 | val_examples 1,500
train_tokens   5,532,869 | val_tokens 62,370 | loss_masked false
```

On disk: `train.bin` 11,065,738 B (= 5,532,869 tok), `val.bin` 124,740 B (= 62,370 tok).

### v1-masked — `data/processed/sft_v1_masked/` (same tokens, now masked)

Same text as v1, but adds loss masks. `meta.json`:

```
train_tokens 5,532,869 | train_loss_tokens 2,673,990   (48% of tokens get loss)
val_tokens   62,370    | val_loss_tokens   29,270
```

### v2 — `scripts/pack_sft_masked.py` → `data/processed/sft_v2/` (loss-masked, multi-turn)

Generated chad conversations (gpt + deepseek). Multi-turn template repeated per turn:
`<|user|>u1<|assistant|>a1<|endoftext|><|user|>u2<|assistant|>a2<|endoftext|>...`

```
train_conversations 19,821 | val_conversations 1,500
train_tokens 3,434,948 | train_loss_tokens 2,708,600   (79% get loss) | val_tokens 256,291
multi_turn true | loss_masked true
```

On disk: `train.bin` 6,869,896 B (= 3,434,948 tok), `train_mask.bin` 3,434,948 B (uint8, 1 byte/token),
`val.bin` 512,582 B, `val_mask.bin` 256,291 B.

### v3 — `data/processed/sft_v3/` (latest, mixed roast + CSV pairs)

```
roast_convos 21,321 | csv_pairs 492,697 | roast_frac_target 0.22 | roast_loss_share 0.22
train_records 512,518 | val_records 1,500
train_tokens 24,317,337 | train_loss_tokens 13,210,783   (54% get loss) | val_tokens 71,309
```

On disk: `train.bin` 48,634,674 B (= 24,317,337 tok), `train_mask.bin` 24,317,337 B (uint8).

---

## The SFT loss mask — `*_mask.bin` (uint8: 1 = train on this token)

Built in `scripts/pack_sft_masked.py` alongside the token stream, **same length**, one byte per token:

```python
for m in msgs:
    ids = TOK.encode(m["content"]).ids
    if m["role"] == "user":
        toks += [USER, *ids]                 # <|user|> + user content
        mask += [0] * (1 + len(ids))         # mask=0  → do NOT train on user turn / its marker
    else:  # assistant
        toks += [ASSISTANT, *ids, EOT]       # <|assistant|> + reply + <|endoftext|>
        mask += [0] + [1] * len(ids) + [1]   # train on reply tokens + the EOT, NOT the marker
```

Semantics:
- **mask = 1** → token contributes to the loss. Set only on the **assistant's reply tokens** and the
  **`<|endoftext|>` that ends each assistant turn** (so the model learns to *generate the reply* and
  to *stop*).
- **mask = 0** → token is context only (no gradient): all user-turn tokens, the `<|user|>` and
  `<|assistant|>` role markers themselves.

The trainer (`train_tpu.py`) **auto-detects** `train_mask.bin`; if present it switches to
response-only (masked) loss, otherwise it trains on the whole sequence. The mask file being `uint8`
and exactly as long as `train.bin` is what makes this a drop-in: token `i`'s mask is byte `i` of the
mask file.

---

## Quick reference — recovering counts from disk

```python
import os
tokens = os.path.getsize("data/processed/split/train.bin") // 2   # uint16 → 2 bytes/token
# train.bin: 8,002,041,234 B → 4,001,020,617 tokens
loss_tokens = sum(np.fromfile("…/train_mask.bin", dtype=np.uint8))  # count of mask==1
```
