# 06 · Compute — The 3-Platform Story

> v3GPT (~**98,913,024** params, ~99M, Hinglish decoder-only transformer) was built across **three
> different compute platforms**, each chosen because it was the cheapest/fastest fit for that one
> stage. This directory documents *how it was run*, not *what the model is* (see
> [`01-architecture`](../01-architecture/README.md)) or *how training was configured*
> ([`05-training`](../05-training/)).

The whole project ran on **$0 of paid compute**. Three platforms, three reasons:

| # | Stage | Platform | Why this platform |
|---|---|---|---|
| 1 | **Tokenizer** | **Local Apple Silicon (MPS / Mac)** | HuggingFace `tokenizers` is a Rust BPE trainer — CPU-bound, finishes in **159 s** on a ~3 GB sample. No accelerator needed; zero reason to leave the laptop. |
| 2 | **Pretraining** (~4B tokens) | **Kaggle free TPU v5e-8** (8 chips) | The only free 8-accelerator box available. **No credit card on file ⇒ cannot be billed.** 20 TPU-hrs/week. A full 4B-token pass fits in ~2 sessions. |
| 3 | **SFT** (instruction tuning) | **Kaggle GPU (Tesla T4)** + a TPU arm | SFT runs are *small* (minutes). The GPU queue is **~empty** (vs the TPU's multi-hour queue), so the GPU is preferred for fast A/B iteration. |
| 4 | **DPO** (preference alignment) | **Kaggle GPU (Tesla T4)** | Loads policy + frozen reference (2× the 99M model) and runs one short preference pass; ran on the **T4** (`kernel_dpo` pins `NvidiaTeslaT4`), same fp16+GradScaler path as SFT. |

> **The full pipeline ran across these platforms:** tokenizer (Mac MPS) → pretrain (TPU v5e-8) →
> SFT v4/v4_2/v4_3 (TPU v5e-8; the `kernel_sftv4*` kernels pin `TpuV5E8`) → **DPO** (GPU **T4**).
> The SFT-vs-DPO split is worth noting: the **shipped SFT v4 line ran on the TPU** (`kernel_sftv4_3_base`
> etc. = `TpuV5E8`), while **DPO specifically used the GPU T4** (`kernel_dpo` = `NvidiaTeslaT4`),
> because DPO holds two model copies and its fp16+GradScaler harness is the CUDA path. The earlier
> v3-era SFT A/B (`kernel_gpu_v3_*`) exercised the GPU SFT path; see [`gpu-sft-compute.md`](./gpu-sft-compute.md).

**Azure was abandoned.** `train.py`'s docstring still says "built for an Azure A100" — that was the
original plan. The Azure free-trial GPU quota returned `ResourceNotAvailableForOffer` (no GPU SKU
allocatable on a free trial), so the pretraining target was re-pointed at Kaggle's free TPU.

---

## The headless Kaggle CLI workflow

Neither pretraining nor SFT was run in a browser notebook. Everything was driven **headless** from
the Mac via `kaggle kernels push`, which uploads a self-contained Python script + a metadata JSON and
runs it on Kaggle's hardware as a "kernel" (a batch job).

### 1. Build a single-file kernel from the training script

The training logic lives in **one source of truth** per platform — `train_tpu.py` (XLA) and
`train.py` (CUDA). A build script slices out the model+harness (everything between `import math` and
`if __name__`) and appends a **driver** (the `Config(...)` for that specific run) into a flat
`*_kernel.py`:

```bash
python scripts/build_tpu_kernel.py full     # -> kernels/kernel/v3gpt_tpu_kernel.py  (pretrain driver)
python scripts/build_gpu_kernel.py sftv3    # -> kernels/kernel_gpu/v3gpt_gpu_kernel.py (SFT driver)
```

The TPU build script (`scripts/build_tpu_kernel.py`) also **prepends a bootstrap** that does the
critical PJRT env-var cleanup (see below). The GPU build script needs no bootstrap — CUDA is
preinstalled on the Kaggle GPU image. Driver phases:

- **TPU** (`build_tpu_kernel.py`): `smoke`, `full`, `sft`, `sftv2`, `sftv3`
- **GPU** (`build_gpu_kernel.py`): `smoke`, `full`, `sftv2`, `sftv3`

### 2. Pair the kernel with `kernel-metadata.json`

Each kernel dir holds a `kernel-metadata.json` that selects the hardware and mounts data. The
**hardware request is the single most important field**:

| Field | TPU value | GPU value | Effect |
|---|---|---|---|
| `machine_shape` | `"TpuV5E8"` | `"NvidiaTeslaT4"` | Requests the accelerator. There is **no** `enable_tpu` field — `machine_shape` is the real lever. Pinning `NvidiaTeslaT4` avoids being assigned a **P100 (sm_60)** the bundled PyTorch can't run (see [`gpu-sft-compute.md`](./gpu-sft-compute.md)). |
| `enable_gpu` | `"false"` | `"true"` | Standard GPU flag (off for TPU). |
| `enable_internet` | `"true"` | `"true"` | Needed for any pip + dataset mounts. |
| `dataset_sources` | data + ckpt | data + ckpt/model | Mount the token `.bin` data and the warm-start checkpoint as read-only inputs under `/kaggle/input/`. |
| `kernel_type` | `"script"` | `"script"` | Batch script (not an interactive notebook). |

### 3. Push and poll

```bash
kaggle kernels push -p kernels/kernel/          # uploads code_file + metadata, enqueues the job
kaggle kernels status vermarjun/<slug>  # poll
kaggle kernels output vermarjun/<slug>  # download logs + /kaggle/working artifacts (best.pt, ckpt.pt)
```

### Verification gate (the smoke driver)

Before any multi-hour `full` push, the **`smoke` driver** runs the REAL 99M model on all 8 chips for
just **30 steps** to verify three gates that each correspond to a real crash that happened
(see [`optimizations-cheatsheet.md`](./optimizations-cheatsheet.md)):

1. **Re-tie gate** — params must equal **98,913,024** (not the un-tied 123,489,024).
2. **Flat step-time gate** — step time must not grow (the `mark_step` fix).
3. **No-OOM gate** — batch 8 must fit HBM (batch 32 OOMed at 24.91 GB).

The smoke driver also exercises `estimate_loss` and `xm.save` (eval at iter 0/15/30, checkpoint at
15/30) and is wrapped in a **1800 s daemon watchdog** so a hang can never burn the session.

### Queue & concurrency behavior

- **TPU kernels QUEUE ~10 min** before running (sometimes hours). GPU kernels have **~no queue**.
- **Kaggle free = exactly 1 concurrent TPU session.** A second `kaggle kernels push` requesting TPU
  errors `Maximum batch TPU session count of 1 reached` and **orphans the slug** — you must wait for
  the first to finish.
- A TPU kernel only gets a TPU **after phone/identity verification**. Before that, a CLI push
  requesting `TpuV5E8` **silently falls back to a CPU box** (it runs, just with no TPU) — a
  confusing failure mode if you forget to verify the account.
- **Session walls:** TPU ~8 h `max_runtime`, GPU ~9 h. The training loop self-checkpoints and stops
  gracefully before the wall (see the time-based graceful-stop note in the cheatsheet).

---

## Summary table — what actually ran

| Platform | Stage | Precision | Effective batch / step | Throughput | Total work | Notes |
|---|---|---|---|---|---|---|
| **Mac MPS / CPU** | Tokenizer (Rust BPE) | n/a (CPU) | — | — | **159 s** on ~3 GB | HuggingFace `tokenizers`; output `artifacts/tokenizer.json` (2.2 MB). |
| **Kaggle TPU v5e-8** (8 chips) | Pretrain ~4B tok | **bf16 autocast** (no GradScaler) | per-core batch 8 × 1024 ctx × 8 chips × grad_accum 1 = **65,536 tok/step** | **~0.19 s/step** steady (0.189 measured) | **61,051 steps** over **2 sessions** (v22 → 8 h wall at iter ~56,500; v23 resumed → 61,051). Final val ≈ **3.77** | xmp.spawn all 8 chips, PJRT; the 5 XLA optimizations in the cheatsheet. |
| **Kaggle GPU T4** (1 GPU) | SFT (v2/v3) | **fp16 autocast + GradScaler** | batch × grad_accum tuned to **32,768 tok/step** (matching TPU A/B) | seconds/step | minutes per run (~312–2,226 steps) | fused AdamW, optional torch.compile (CUDA-only), pin_memory. ~no queue. |
| **Kaggle TPU v5e-8** | SFT arm (v2/v3) | bf16 | 32,768 tok/step | ~0.19 s/step | minutes | Same harness as pretrain; used when the GPU was busy. The shipped **v4/v4_2/v4_3** SFT line also ran here (`kernel_sftv4*` = `TpuV5E8`). |
| **Kaggle GPU T4** (1 GPU) | **DPO** (preference align) | **fp16 autocast + GradScaler** | — | seconds/step | one short pass (minutes) | Policy + frozen reference (2× 99M) warm-started from SFT v4_3 `best.pt`; `kernel_dpo` pins `NvidiaTeslaT4`. |

> **Never on the local Mac:** the tokenizer trains on MPS, and **inference** (load ~0.5 GB + generate)
> runs fine on MPS. **Training never does** — a 100M fp32 batch-8 + AdamW + warm-start checkpoint
> exhausted the Mac's unified memory and nearly crashed the machine. Mac = tokenizer + inference only.

See the deep-dives:
- [`tpu-pretraining-compute.md`](./tpu-pretraining-compute.md) — v5e-8 hardware, PJRT/xmp.spawn, the
  batch/step math, the HBM/SDPA memory analysis.
- [`gpu-sft-compute.md`](./gpu-sft-compute.md) — T4 vs P100 gotcha, single-GPU batch, fp16 vs bf16,
  the CUDA-only optimizations, the never-train-on-MPS rule.
- [`optimizations-cheatsheet.md`](./optimizations-cheatsheet.md) — every compute optimization, the
  exact bug it fixed, and where it lives in the code.
