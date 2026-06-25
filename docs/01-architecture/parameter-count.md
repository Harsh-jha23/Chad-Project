# v3GPT — Exact Parameter Count

**Total (with weight tying): 98,913,024 parameters (~99M).**
**Without tying (untied `lm_head` instantiated before re-tie): 123,489,024.**
**Difference: 24,576,000 = `vocab_size × d_model` = 32000 × 768 = the untied output head.**

All numbers below are computed directly from the final `train_tpu.py` config
(`vocab_size=32000`, `d_model=768`, `n_layers=12`, `n_heads=12`, `n_kv_heads=3`,
`head_dim=64`, `d_ff=2048`) and verified to **sum exactly** to 98,913,024. Every
`nn.Linear` is `bias=False`, so a Linear's params = `in_features × out_features` with no
bias term.

---

## Token embedding

`tok_emb = nn.Embedding(32000, 768)`

```
32000 × 768 = 24,576,000
```

With tying this same tensor **is** the `lm_head`, so it is counted **once**.

---

## Per transformer block

`head_dim = d_model / n_heads = 768 / 12 = 64`

### Attention (`GroupedQueryAttention`)

| Param | Shape | Count |
|---|---|---|
| `wq` | 768 × (12·64=768) | 589,824 |
| `wk` | 768 × (3·64=192) | 147,456 |
| `wv` | 768 × (3·64=192) | 147,456 |
| `wo` | (12·64=768) × 768 | 589,824 |
| **Attention subtotal** | | **1,474,560** |

### Two RMSNorms (gain vectors)

| Param | Shape | Count |
|---|---|---|
| `attn_norm.weight` | 768 | 768 |
| `ffn_norm.weight` | 768 | 768 |
| **Norm subtotal** | | **1,536** |

### Feed-forward (`SwiGLU`)

| Param | Shape | Count |
|---|---|---|
| `w_gate` | 768 × 2048 | 1,572,864 |
| `w_up` | 768 × 2048 | 1,572,864 |
| `w_down` | 2048 × 768 | 1,572,864 |
| **FFN subtotal** | | **4,718,592** |

### Block total

```
1,474,560  (attention)
+   1,536  (2 × RMSNorm)
+4,718,592 (SwiGLU)
= 6,194,688  per block
```

---

## All 12 blocks

```
6,194,688 × 12 = 74,336,256
```

---

## Final RMSNorm

`norm.weight` (after the last block, before `lm_head`):

```
768
```

---

## LM head

`lm_head = nn.Linear(768, 32000, bias=False)`, **tied** → `lm_head.weight is tok_emb.weight`.

```
0  additional parameters (shares the token embedding tensor)
```

Untied it would add `768 × 32000 = 24,576,000`.

---

## Grand total (tied)

| Module | Parameters |
|---|---|
| Token embedding (= tied lm_head) | 24,576,000 |
| 12 transformer blocks | 74,336,256 |
| Final RMSNorm | 768 |
| LM head (tied → 0 extra) | 0 |
| **TOTAL** | **98,913,024** |

```
24,576,000 + 74,336,256 + 768 = 98,913,024  ✓
```

### Untied cross-check
```
98,913,024 + 24,576,000 (untied lm_head) = 123,489,024  ✓
```

This is exactly the "before re-tie on XLA" number; the extra 24,576,000 is the duplicated
output head that weight tying eliminates.

---

## Non-embedding parameter count

The conventional way to quote model size (`num_params(non_embedding=True)` subtracts the
token-embedding tensor):

```
98,913,024 − 24,576,000 = 74,337,024  non-embedding parameters
```

(Equivalently: 74,336,256 across the 12 blocks + 768 final-norm = 74,337,024.)

---

## Tokens-per-parameter ratio — and why ~99M on 4B tokens is *under*-trained

Pretraining corpus ≈ **4,000,000,000 tokens**; model ≈ **98,913,024 params**.

```
4e9 / 98,913,024 ≈ 40.4 tokens/parameter
```

**40 tok/param is UNDER-trained, not over-fed.** Context:

- **Chinchilla compute-optimal** is ~**20 tok/param** — but that frontier minimizes loss for
  a *fixed training-compute budget*, not for a fixed (small) model you intend to deploy.
- Small models are deliberately **overtrained far past Chinchilla**, because for a model you
  will run at inference, paying extra training FLOPs to squeeze a smaller model is worth it.
  E.g. **SmolLM-135M trained on ~600B tokens ≈ 4,400 tok/param** — ~100× more than v3GPT's 40.
- So v3GPT at 40 tok/param has plenty of headroom; it is **nowhere near saturated**.

**The real bottleneck is not over-feeding — it is (a) the scarcity of clean romanized
Hinglish data and (b) free Kaggle TPU session hours.** More/cleaner Hinglish tokens and
more TPU time would both straightforwardly improve the model; over-training risk is not the
constraint. (This is why `dropout=0.0`: at 40 tok/param the model isn't memorizing the
corpus, so there's nothing to regularize.)

Final pretraining validation loss ≈ **3.77** (bf16, Kaggle TPU v5e-8).
