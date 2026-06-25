# v3GPT — Transformer Architecture Overview

**v3GPT is a ~99M-parameter decoder-only transformer**, hand-written from scratch in
PyTorch as a modern Llama-/Mistral-style stack, trained on romanized Hinglish to become
a savage/funny Hinglish roast bot.

This document covers the **network shape and the design choices**. For component-level
mechanics see [`components.md`](./components.md); for the exact parameter accounting see
[`parameter-count.md`](./parameter-count.md).

---

## ⚠️ Scaffold-vs-Final discrepancy — READ THIS FIRST

There are **two configs in this repo and they describe two different models.** Do not
confuse them.

| | **Scaffold (NOT trained)** | **Final model (TRAINED)** |
|---|---|---|
| Source of truth | `src/v3gpt/config.py` `ModelConfig`, `README.md` (root) | `train_tpu.py` `class Config`, `train.py` |
| `vocab_size` | 8192 | **32000** |
| `max_seq_len` | 512 | **1024** |
| `d_model` | 384 | **768** |
| `n_layers` | 6 | **12** |
| `n_heads` (query) | 6 | **12** |
| `n_kv_heads` | 2 | **3** |
| `d_ff` | derived → 1024 | **2048** |
| Param count | ~12.6M | **98,913,024 (~99M)** |

The `src/v3gpt/` package and the root `README.md` are the **initial learning scaffold** —
the small shape I used to learn the mechanics and pass the overfit-a-batch test on Apple
MPS. **The model that was actually pretrained on 4B tokens on the Kaggle TPU is the
`train_tpu.py` config (768 / 12 / 12·3 / 32000).**

The architecture *classes* (`RMSNorm`, `GroupedQueryAttention`, `SwiGLU`, `Block`,
`Transformer`, plus the RoPE functions) in `train_tpu.py` are **byte-for-byte the same
logic** as the `src/v3gpt/model/*.py` modules — they were inlined into the single training
script so a Kaggle TPU session has no package-import dependency. Same math, different
hyper-parameters.

---

## Final model config (authoritative — `train_tpu.py` / `train.py`)

```python
vocab_size      = 32000      # 32k byte-level BPE tokenizer
max_seq_len     = 1024       # context window
d_model         = 768        # residual-stream / embedding width
n_layers        = 12         # transformer blocks
n_heads         = 12         # query heads
n_kv_heads      = 3          # key/value heads (GQA)  -> n_rep = 4
d_ff            = 2048       # SwiGLU hidden width
head_dim        = 64         # = d_model / n_heads = 768 / 12
tie_embeddings  = True       # lm_head.weight is tok_emb.weight
rope_theta      = 10000.0    # RoPE base frequency
norm_eps        = 1e-5       # RMSNorm epsilon
dropout         = 0.0        # over-fed corpus -> no overfit -> no dropout
```

**Parameter count: 98,913,024 (~99M) with weight tying.**
Before tying (the untied `lm_head` that PyTorch instantiates before the re-tie on XLA) it
reports **123,489,024**. The difference is exactly `vocab_size × d_model = 32000 × 768 =
24,576,000` — the untied output projection. See [`parameter-count.md`](./parameter-count.md).

---

## The component stack (Llama-/Mistral-style)

| Component | Choice | Why (1–2 lines) | File(s) |
|---|---|---|---|
| Tokenizer | Byte-level BPE, 32k | No `<unk>`; bytes cover all of romanized Hinglish + emoji + code-switching. | `src/v3gpt/tokenizer/` |
| Positional encoding | RoPE (rotary) | Encodes **relative** position by rotating Q/K; extrapolates better than learned absolute embeddings, adds zero parameters. | `rope.py` |
| Attention | Grouped-Query (GQA), 12 Q / 3 KV | Shrinks the KV-cache 4× at inference (memory/bandwidth) with negligible quality loss vs full MHA. | `attention.py` |
| Feed-forward | SwiGLU (3 matrices) | Gated SiLU FFN; beats ReLU/GELU FFN at equal params — the Llama/Mistral/PaLM choice. | `feedforward.py` |
| Normalization | RMSNorm, **pre-norm** | Cheaper than LayerNorm (no mean/no bias), equally effective; pre-norm gives a clean gradient highway so deep stacks train stably without warmup tricks. | `rmsnorm.py`, `block.py` |
| Output head | Tied `lm_head` | `lm_head.weight = tok_emb.weight`; saves 24.576M params and couples input/output representations (helps when data is scarce). | `transformer.py` |

This is the same recipe as Llama 2/3 and Mistral 7B, scaled down to ~99M.

---

## The architecture never changed — same 99M for pretrain, SFT, DPO

The exact `train_tpu.py` config above (768 / 12 / 12·3 / 32000, 98,913,024 params) is the
**only** model in the project. Everything built on top of it reuses this frozen architecture
byte-for-byte:

- **SFT (v1…v4_3)** warm-starts these same weights — no shape change, just continued training
  with a loss mask. `train_dpo.py`'s `Transformer` is the **identical class** (verified:
  `load_state_dict(strict=True)` matches), and DPO instantiates it **twice** — once as the
  trainable **policy**, once as a **frozen reference** (`ref.eval(); ref.requires_grad_(False)`).
  Both init from the same SFT v4_3 `best.pt`.
- **The calc/gif TOOL system adds NO new tokens.** The tool tags `<calc>` / `<gif>` / `<result>`
  (and their closers) are emitted as **ordinary plain-text strings inside the assistant reply**,
  then BPE-encoded like any other text (`scripts/build_sft_v4.py`: the gif tag is appended to the
  reply string — `a = rec["a"] + f" <gif>{rec['gif']}</gif>"` — *before* `TOK.encode(...)`). They
  are **not** special tokens and were **not** added to the vocab. The tokenizer's `vocab_size`
  stays **32000** and the max token id ever used stays **≤ 31999**, so the embedding table and
  tied `lm_head` are unchanged. (See [`02-tokenizer`](../02-tokenizer/README.md).)

---

## Forward pipeline

```
token ids (B, T)
   │
   ▼  tok_emb : nn.Embedding(32000, 768)
x = embeddings (B, T, 768)
   │
   ▼  × 12 transformer blocks (pre-norm residual):
   │     x = x + attn(RMSNorm(x), cos, sin)   # GQA + RoPE, causal
   │     x = x + ffn(RMSNorm(x))              # SwiGLU
   ▼
final RMSNorm(x)
   │
   ▼  lm_head : Linear(768, 32000, bias=False)   # weight tied to tok_emb
logits (B, T, 32000)
   │
   ▼  (training) F.cross_entropy(..., ignore_index=-100)
loss
```

RoPE cos/sin tables are precomputed once for `max_seq_len=1024` and registered as
**non-persistent buffers** (`rope_cos`, `rope_sin`): they move with `.to(device)` but are
**not** saved in checkpoints — they are cheap to recompute and fully determined by the
config. Each forward slices them to the current sequence length `[:T]`.

---

## Pre-norm residual structure

Every block has **two sub-layers**, each wrapped in a residual connection, with the norm
applied to the **input** of the sub-layer (pre-norm), not the output (post-norm):

```python
x = x + dropout(attn(attn_norm(x), cos, sin))   # attention sub-layer
x = x + dropout(ffn(ffn_norm(x)))               # feed-forward sub-layer
```

- **Pre-norm** (normalize-then-sublayer-then-add) keeps an unobstructed identity path —
  the residual stream — straight from the embedding to the final norm. Gradients flow
  through it without passing through a norm, so 12 layers train stably without the careful
  learning-rate warmup the original post-norm transformer needed.
- `dropout=0.0` in the final run, so the `nn.Dropout` is an identity passthrough.
- A **final RMSNorm** is applied once after the last block, before the `lm_head`.

---

## Why each modern choice (one line each)

- **Decoder-only / causal**: it's a generative chatbot; `F.scaled_dot_product_attention(is_causal=True)` masks the future.
- **RoPE over learned positional embeddings**: relative-position aware, parameter-free, length-extrapolating.
- **GQA over MHA**: 3 KV heads instead of 12 → 4× smaller KV-cache at inference.
- **SwiGLU over ReLU/GELU FFN**: gated activation, consistently better at equal parameters.
- **RMSNorm over LayerNorm**: drops the mean-centering and bias; cheaper, equally good.
- **Pre-norm over post-norm**: stable deep training, no warmup gymnastics.
- **Weight tying**: −24.576M params, ties input/output embedding spaces.
- **No biases on any `nn.Linear`**: the pre-norm already absorbs shifts; biases are dead weight.
- **`dropout=0.0`**: the corpus is over-fed relative to model size, so there's no overfitting to regularize.

---

## Files in this folder

- [`README.md`](./README.md) — this overview.
- [`components.md`](./components.md) — deep dive on RoPE, GQA, SwiGLU, RMSNorm, init, weight tying.
- [`parameter-count.md`](./parameter-count.md) — exact additive breakdown summing to 98,913,024.
