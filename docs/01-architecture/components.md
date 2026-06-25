# v3GPT — Component Deep Dives

Exact mechanics of each architectural component, verified against
`train_tpu.py` (the trained config) and the byte-identical `src/v3gpt/model/*.py` modules.

Final-config constants used throughout:
`d_model=768`, `n_heads=12`, `n_kv_heads=3`, `head_dim=64`, `d_ff=2048`, `n_layers=12`,
`vocab_size=32000`, `max_seq_len=1024`, `rope_theta=10000.0`, `norm_eps=1e-5`.

---

## 1. RoPE — Rotary Positional Embeddings

**Files:** `src/v3gpt/model/rope.py`; inlined in `train_tpu.py` lines 104–119.

RoPE injects position by **rotating** the query and key vectors by an angle that depends on
the absolute position, such that the Q·K dot product ends up depending only on the
**relative** distance `(m − n)`. Convention is the "rotate-half" form (GPT-NeoX / HF Llama).

**head_dim must be even** — RoPE rotates channels in pairs. Here `head_dim = 768/12 = 64`
(even ✓). RoPE is applied to **q and k only** (never v).

### Precompute the cos/sin cache

```python
def precompute_rope_cache(head_dim, max_seq_len, theta):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    angles   = torch.outer(torch.arange(max_seq_len).float(), inv_freq)  # (S, head_dim/2)
    angles   = torch.cat((angles, angles), dim=-1)                       # (S, head_dim)
    return angles.cos(), angles.sin()
```

- `inv_freq`: one frequency per channel-pair, `theta^(-2i/head_dim)` for `i ∈ {0, 2, …, 62}`
  → length `head_dim/2 = 32`. Low `i` = high frequency (fast rotation); high `i` = low.
  With `theta=10000`, frequencies span `1.0` (i=0) down to `10000^(-62/64) ≈ 1.3e-4`.
- `outer(positions, inv_freq)`: angle for every `(position, pair)` → shape `(1024, 32)`.
- `cat((angles, angles), -1)`: duplicates to `(1024, 64)` so the table lines up with the
  rotate-half layout, where the first and second halves of the head share frequencies.
- Computed **once** for `max_seq_len=1024`, stored as non-persistent buffers `rope_cos`,
  `rope_sin`; sliced `[:T]` each forward.

### rotate_half and apply

```python
def rotate_half(x):                 # [x1, x2] -> [-x2, x1]
    x1, x2 = x.chunk(2, dim=-1)     # pairs channel i with channel i + head_dim/2
    return torch.cat((-x2, x1), dim=-1)

def apply_rotary_emb(x, cos, sin):  # x: (B, T, n_heads, head_dim)
    cos = cos[None, :, None, :].to(x.dtype)   # broadcast over batch & head axes
    sin = sin[None, :, None, :].to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)
```

`rotate_half` pairs channel `i` with `i + head_dim/2` (i.e. `i` with `i+32`), not adjacent
channels — this is the HF/NeoX pairing, matching the duplicated cos/sin table. The result
`x·cos + rotate_half(x)·sin` is the standard 2-D rotation of each channel-pair.

---

## 2. GQA — Grouped-Query Attention

**Files:** `src/v3gpt/model/attention.py`; inlined in `train_tpu.py` lines 122–151.

**12 query heads, 3 KV heads → `n_rep = n_heads / n_kv_heads = 4`.** Each KV head is shared
by 4 query heads (3 groups of 4). `head_dim = 64`.

### Projection shapes (all `bias=False`)

| Proj | `nn.Linear(in, out)` | Shape | Params |
|---|---|---|---|
| `wq` | `Linear(768, 12·64=768)` | 768 → 768 | 589,824 |
| `wk` | `Linear(768, 3·64=192)` | 768 → 192 | 147,456 |
| `wv` | `Linear(768, 3·64=192)` | 768 → 192 | 147,456 |
| `wo` | `Linear(12·64=768, 768)` | 768 → 768 | 589,824 |

The asymmetry (`wk`/`wv` output only `192 = 3·64` vs `wq`'s `768 = 12·64`) **is** the GQA
parameter saving: full MHA would make `wk`/`wv` output 768 each. No bias anywhere — the
pre-norm handles shifts.

### Forward

```python
B, T, _ = x.shape
q = self.wq(x).view(B, T, 12, 64)   # (B, T, n_heads,    head_dim)
k = self.wk(x).view(B, T,  3, 64)   # (B, T, n_kv_heads, head_dim)
v = self.wv(x).view(B, T,  3, 64)
q, k = apply_rotary_emb(q, cos, sin), apply_rotary_emb(k, cos, sin)  # RoPE on Q,K only
q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)    # (B, heads, T, hd)
k, v = repeat_kv(k, 4), repeat_kv(v, 4)                              # 3 KV heads -> 12
out = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                     dropout_p=dropout_p if training else 0.0)
return self.wo(out.transpose(1, 2).contiguous().view(B, T, -1))
```

### repeat_kv mechanics

```python
def repeat_kv(x, n_rep):                       # x: (B, n_kv, S, hd)
    if n_rep == 1: return x
    b, n_kv, s, hd = x.shape
    return (x[:, :, None, :, :]
              .expand(b, n_kv, n_rep, s, hd)    # view, no copy
              .reshape(b, n_kv * n_rep, s, hd)) # (B, n_kv*n_rep, S, hd) = (B, 12, S, 64)
```

`expand` is a zero-copy view; `reshape` materializes the 4× replication so each KV head
lines up with the 4 query heads that share it. (Production kernels avoid materializing this;
the readable version is fine here.)

### Attention core

`F.scaled_dot_product_attention(..., is_causal=True)` fuses scaling by `1/√head_dim`, the
causal mask (token attends to itself + past, never future), softmax, and the V-matmul into
one FlashAttention-style kernel. The `src/` version additionally carries a readable manual
fallback `_manual_attention` (`softmax(QKᵀ/√head_dim + causal_mask)·V`) gated by
`use_sdpa`; the trained `train_tpu.py` path always uses SDPA.

### Why GQA

At inference the K/V tensors are cached for every past token, and that cache dominates
memory/bandwidth. 3 KV heads instead of 12 → **4× smaller KV-cache**, faster cheaper
generation, with negligible quality loss vs full MHA.

---

## 3. SwiGLU — Gated Feed-Forward

**Files:** `src/v3gpt/model/feedforward.py`; inlined in `train_tpu.py` lines 154–162.

Three weight matrices (a classic FFN has two), all `bias=False`:

| Matrix | `nn.Linear` | Shape | Params |
|---|---|---|---|
| `w_gate` | `Linear(768, 2048)` | 768 → 2048 | 1,572,864 |
| `w_up`   | `Linear(768, 2048)` | 768 → 2048 | 1,572,864 |
| `w_down` | `Linear(2048, 768)` | 2048 → 768 | 1,572,864 |

```python
def forward(self, x):
    return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
```

`silu(w_gate(x))` is a smooth, non-monotonic learned gate (`SiLU(z) = z·sigmoid(z)`) that
modulates `w_up(x)` element-wise; `w_down` projects back to `d_model`. This is the
Llama/Mistral/PaLM FFN and beats plain ReLU/GELU FFN at equal parameters.

### The `d_ff = 2048` sizing — NOT arbitrary

The trained model **hardcodes `d_ff = 2048`**, but this is *exactly* what the Llama SwiGLU
sizing rule (`config.py::_default_ffn_width`) yields for `d_model=768`:

```python
hidden   = int(2/3 * 4 * d_model)                  # 2/3 * 4 * 768 = 2048.0 -> 2048
multiple = 64
d_ff     = multiple * ((hidden + multiple - 1) // multiple)   # round up to /64 -> 2048
```

**Rationale of the rule:** a vanilla FFN uses `hidden = 4·d_model`. SwiGLU has 3 matrices
instead of 2, so to keep total FFN params comparable Llama scales by `2/3`
(→ `8/3·d_model`), then rounds up to a multiple of 64 for hardware efficiency. For
`d_model=768`, `8/3·768 = 2048.0` is already a clean multiple of 64, so the rule and the
hardcoded value coincide exactly. `d_ff / d_model = 2048 / 768 = 2.667 = 8/3` ✓.

(Note: the *scaffold* `d_model=384` would give `8/3·384 = 1024`, which is why the scaffold's
derived `d_ff` is 1024, not 2048.)

---

## 4. RMSNorm — Root-Mean-Square Normalization

**Files:** `src/v3gpt/model/rmsnorm.py`; inlined in `train_tpu.py` lines 93–101.

LayerNorm centers (subtract mean) **and** scales. RMSNorm drops centering and only
rescales by the root-mean-square — cheaper (no mean, no bias), equally effective.

```python
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))   # learnable per-channel gain, init 1

    def forward(self, x):
        normed = x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)
        return normed.type_as(x) * self.weight
```

- Statistic is over the **last (feature) dim**: `rms(x) = sqrt(mean(x_i²) + eps)`.
- **Computed in fp32 internally** (`x.float()` before the `rsqrt`), then cast back via
  `type_as(x)` — critical for numerical stability when training in **bf16**, whose
  ~7-bit mantissa would otherwise make the variance estimate noisy.
- `eps = 1e-5` guards divide-by-zero.
- One **learnable weight** vector of length `dim` (= 768), initialized to all-ones so the
  layer starts as an identity-preserving rescale.
- **Placement:** pre-norm — `attn_norm` before attention, `ffn_norm` before the FFN, plus
  one **final** `norm` after the last block. That's `2 × 12 + 1 = 25` RMSNorms total
  (24,576 + 768 = 25,344 params, all gain vectors).

---

## 5. Weight Initialization

**File:** `train_tpu.py` lines 193–197; `src/v3gpt/model/transformer.py::_init_weights` +
`_scale_residual_projections`.

Two-pass GPT-2-style init:

**Pass 1 — base init (`self.apply(self._init)`):**
```python
nn.Linear   -> nn.init.normal_(weight, mean=0.0, std=0.02); zeros_(bias) if present
nn.Embedding-> nn.init.normal_(weight, mean=0.0, std=0.02)
```
All linears are bias-free here, so only weights get initialized.

**Pass 2 — residual-projection rescale (overwrites a subset):**
```python
scale = 0.02 / math.sqrt(2 * n_layers)   # = 0.02 / sqrt(24) ≈ 0.004082
for name, p in self.named_parameters():
    if name.endswith(("wo.weight", "w_down.weight")):
        nn.init.normal_(p, 0.0, scale)
```

**Why:** every block writes **two** contributions into the residual stream (attention-out
via `wo`, FFN-out via `w_down`), so after `N` layers the residual variance has grown
~`2N`-fold. GPT-2 counteracts this growth by shrinking exactly those two output projections
by `1/√(2N)` at init, keeping activation magnitudes well-behaved in deep stacks. With
`n_layers=12`, `scale = 0.02/√24 ≈ 0.00408`. This targets `wo.weight` and `w_down.weight`
across all 12 blocks (24 matrices).

---

## 6. Weight Tying

**File:** `train_tpu.py` lines 187–189; `src/v3gpt/model/transformer.py` lines 33–40.

```python
self.lm_head = nn.Linear(d_model, vocab_size, bias=False)   # 768 -> 32000
if cfg.tie_embeddings:
    self.lm_head.weight = self.tok_emb.weight                # same tensor object
```

The input embedding (`tok_emb`, maps token→vector) and output projection (`lm_head`, maps
vector→token-logits) are forced to be the **same matrix**. This:

- **Saves `vocab_size × d_model = 32000 × 768 = 24,576,000` parameters** — the entire
  untied `lm_head`. (This is the exact gap between the 123,489,024 untied count PyTorch
  briefly reports and the 98,913,024 tied count.)
- Couples the input and output token representations, which empirically helps small models /
  scarce-data regimes.

The `lm_head` is preceded by the **final RMSNorm**: `logits = lm_head(norm(x))`.

> **XLA gotcha:** under PyTorch/XLA the tie can be silently broken when the module is moved
> to the TPU device (the assignment creates a shared Python reference that XLA may clone).
> The training harness **re-ties** after device placement; that pre-re-tie moment is when
> the param count shows 123,489,024 instead of 98,913,024.
