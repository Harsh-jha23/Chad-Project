# 06 · Compute — GPU SFT Deep Dive

> SFT (instruction tuning of the pretrained base) ran on a **Kaggle GPU — Tesla T4 (sm_75)**, single
> GPU, **fp16 + GradScaler**, with **fused AdamW** and optional **torch.compile** (both CUDA-only).
> The GPU was preferred over the TPU for SFT because SFT runs are *small* (minutes) and the GPU queue
> is **~empty** vs the TPU's multi-hour queue. Source: `train.py` + `scripts/build_gpu_kernel.py` +
> `kernels/kernel_gpu_v3_base/` & `kernels/kernel_gpu_v3_v1cont/` metadata.

Cross-refs: model definition → [`01-architecture`](../01-architecture/README.md); SFT data/packing →
[`04-sft-data-and-distillation`](../04-sft-data-and-distillation/); optimization↔bug table →
[`optimizations-cheatsheet.md`](./optimizations-cheatsheet.md).

---

## The T4-vs-P100 gotcha (pin the machine_shape)

Kaggle's GPU pool serves **two** accelerators: **Tesla T4 (sm_75)** and **Tesla P100 (sm_60)**. If you
don't pin one, Kaggle may assign a **P100** — and the bundled PyTorch wheel on the Kaggle image is
**not built for sm_60**, so every CUDA op dies with:

```
RuntimeError: CUDA error: no kernel image is available for execution on the device
```

**Fix:** pin a T4 in `kernel-metadata.json`:

```json
{ "enable_gpu": "true", "machine_shape": "NvidiaTeslaT4", ... }
```

Both SFT GPU kernels (`kernel_gpu_v3_base`, `kernel_gpu_v3_v1cont`) set
`"machine_shape": "NvidiaTeslaT4"`. This is the GPU analogue of the TPU's `"machine_shape": "TpuV5E8"`
— `machine_shape` is the real hardware lever in both cases.

> **DPO ran on this same T4 GPU path.** Preference optimization (`train_dpo.py`) is the other run
> that lives on Kaggle GPU: `kernels/kernel_dpo/kernel-metadata.json` sets `"enable_gpu": "true"` +
> `"machine_shape": "NvidiaTeslaT4"`, mounting the SFT-v4_3 model + the DPO pairs. Like the SFT GPU
> runs it uses **fp16 autocast + GradScaler** on cuda (`train_dpo.py`: `autocast(cuda, float16)` +
> `GradScaler(enabled=dev_type=="cuda")`) and the same T4-pin gotcha applies. (See
> [`08-dpo-alignment`](../08-dpo-alignment/) for the algorithm; this page only records *where it ran*.)

**Queue advantage:** GPU kernels start almost immediately (**~no queue**), vs TPU kernels that queue
~10 min (sometimes hours). For the small SFT runs (~3–8 min of compute), the GPU's instant start makes
it the default; the TPU arm (`build_tpu_kernel.py sft/sftv2/sftv3`) exists for when the GPU is busy.

---

## Single-GPU effective batch (≈0.5M tok/step via grad_accum)

A single T4 can't hold the 8-chip TPU's per-step batch, so the GPU path uses **gradient accumulation**
to reach the same effective batch:

### Pretraining-shaped GPU config (`full` driver in `build_gpu_kernel.py`)

```python
cfg = Config(epochs=0.5, batch_size=16, grad_accum=32, compile_model=True)
# tokens_per_step = 16 × 1024 × 32 = 524,288  ≈ 0.5M tok/step  (matches the 8-core TPU effective batch)
```

`tokens_per_step = batch_size × max_seq_len × grad_accum` (no `world` factor — single GPU). 32
micro-batches of 16 sequences accumulate before each optimizer step ⇒ ~0.5M-token effective batch,
matching the TPU.

### SFT-shaped GPU config (the runs that actually shipped)

SFT runs use a **smaller** effective batch (matching the TPU SFT A/B exactly so GPU and TPU runs are
comparable): **32,768 tok/step** = 32 sequences × 1024 ctx.

| SFT phase | GPU driver | batch × grad_accum | tok/step | ~steps | Notes |
|---|---|---|---|---|---|
| **v2** (`sftv2`) | `build_gpu_kernel.py sftv2` | 16 × 2 = 32 seqs | 32,768 | ~312 | `compile_model=False` (3-min run). |
| **v3** (`sftv3`) | `build_gpu_kernel.py sftv3` | **4 × 8** = 32 seqs | 32,768 | ~2,226 | **batch 4, not 16** — see SDPA note below. |

> **Why SFT v3 uses batch 4 (not 16).** Same root cause as the TPU OOM: `F.scaled_dot_product_attention`
> on the T4's sm_75 has **no flash-attention kernel** available in this stack, so SDPA materializes the
> full score matrix. At batch 16 that OOMs the T4 (~14.5 GB). Dropping to **batch 4 × grad_accum 8**
> keeps the same 32-sequence effective batch while fitting memory. (The `sftv2` run at batch 16 fit
> because its sequences/packing were lighter; `sftv3` is the larger ~24.3M-tok pack.)

All SFT runs are **warm-started** (`warm_start=True`): load the base (or v1-SFT) **weights only**,
fresh optimizer + LR schedule from iter 0, `lr=5e-5` (~12× below the 6e-4 pretrain peak — adapt, don't
wreck), and are **loss-masked** (`train_mask.bin` auto-detected → loss only on response tokens). The
A/B is `base→v3` vs `v1-SFT→v3`: identical config, only the mounted warm-start checkpoint differs
(`resume_dir=""` → glob finds the one mounted `ckpt.pt`).

---

## fp16 + GradScaler vs TPU bf16 (the precision split)

Kaggle GPUs (T4/P100) **have no usable bf16**, so the CUDA path uses **fp16 autocast + GradScaler** —
the opposite of the TPU's bf16-no-scaler:

```python
ctx    = torch.autocast(device_type="cuda", dtype=torch.float16)   # fp16, NOT bf16
scaler = torch.cuda.amp.GradScaler(enabled=True)                   # required: fp16 underflows without it
...
scaler.scale(loss).backward()
scaler.unscale_(optimizer)                 # unscale before grad-clip
torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
scaler.step(optimizer); scaler.update()
```

fp16 has a narrow exponent range, so small gradients underflow to zero — `GradScaler` multiplies the
loss up before backward and divides grads back down after, preventing underflow. bf16 (TPU) has fp32's
exponent range, so it needs no scaler.

`torch.set_float32_matmul_precision("high")` enables **TF32** for any residual fp32 matmuls on CUDA.

---

## CUDA-only speed optimizations (absent on TPU)

| Optimization | GPU (`train.py`) | TPU (`train_tpu.py`) |
|---|---|---|
| **Fused AdamW** | `torch.optim.AdamW(..., fused=(device=="cuda"))` — single fused CUDA kernel for the optimizer step | **not used** (no fused AdamW on XLA) |
| **torch.compile** | `model = torch.compile(model)` when `compile_model and device=="cuda"` (~1.5–2× on CUDA); kept the **un-compiled `raw_model`** for checkpoint saving | **not used** (XLA already compiles the graph) |
| **pin_memory + non_blocking H2D** | `x.pin_memory().to(device, non_blocking=True)` — pinned host buffers let the copy overlap GPU compute; the loop also **prefetches the next batch** while the GPU works on the current one | n/a (TPU host transfer differs) |
| **GradScaler** | yes (fp16) | no (bf16) |

These four (fused AdamW, torch.compile, pin_memory/non_blocking, GradScaler) are exactly the CUDA
tricks that have **no XLA equivalent** — on the TPU the XLA compiler subsumes them.

---

## The hard rule: NEVER train on the local Mac (MPS)

`train.py` has an MPS fallback in its device selection, but **training on MPS is forbidden**:

> A 100M model in **fp32**, batch 8, **AdamW** (2 extra moment tensors per param) + a warm-start
> checkpoint loaded into memory **exhausted the Mac's unified memory and nearly crashed the machine.**

- **Mac = tokenizer training + inference ONLY.** Inference (load ~0.5 GB + generate) on MPS is fine
  and is how the base/SFT models are spot-checked locally.
- The `scaler` is created with `enabled=(dev_type=="cuda")`, and `ctx` is `nullcontext()` on MPS/CPU —
  i.e. the code *runs* on MPS, but it runs in fp32 with no AMP, which is exactly the memory-blowup
  path. Treat the MPS branch as inference-only.

All real training goes to Kaggle: **pretraining → TPU v5e-8**, **SFT → GPU T4** (or the TPU SFT arm).
