# 06 · Compute — TPU Pretraining Deep Dive

> Pretraining ran on a **Kaggle free TPU v5e-8** (8 chips, bf16-native), driven headless via
> `kaggle kernels push`. The ~4B-token pass took **61,051 steps** at **~0.19 s/step** across **two
> ~8 h sessions** and reached final validation loss **≈ 3.77**. Source: `train_tpu.py` +
> `scripts/build_tpu_kernel.py` (`full` driver) + `kernels/kernel/kernel-metadata.json`.

Cross-refs: model definition → [`01-architecture`](../01-architecture/README.md); exact param math →
[`parameter-count.md`](../01-architecture/parameter-count.md); the optimization↔bug table →
[`optimizations-cheatsheet.md`](./optimizations-cheatsheet.md).

---

## The hardware: TPU v5e-8

- **8 TPU v5e chips**, one process per chip (8 replicas). `xr.world_size()` returns **8**.
- **~15.75 GB HBM per chip** (the OOM log reports the ceiling as `15.75G hbm`).
- **bf16-native.** TPUs do bf16 matmuls in hardware, so there is **no GradScaler** and **no fp16** —
  just `torch.autocast(device_type="xla", dtype=torch.bfloat16)`. (Contrast the GPU path, which needs
  fp16 + GradScaler because Kaggle's T4/P100 have no usable bf16.)
- **Free tier:** 20 TPU-hrs/week, **1 concurrent session**, ~8 h `max_runtime` per session,
  ~10 min queue before a kernel starts. No credit card ⇒ cannot be billed.

### The image is pre-provisioned — do NOT pip-install torch_xla

On an identity-verified Kaggle account, the TPU VM ships **`torch_xla` 2.8.0 PREINSTALLED** and the
TPU already configured. `scripts/build_tpu_kernel.py`'s `BOOTSTRAP` therefore installs **nothing** —
pip-installing `torch_xla` would clobber the working stack. The bootstrap's entire job is to remove
two env vars and print the versions:

```python
import os
os.environ.pop("TPU_PROCESS_ADDRESSES", None)   # set by the Kaggle image; breaks PJRT spawn
os.environ.pop("CLOUD_TPU_TASK_ID", None)        # ditto
import torch, torch_xla
print("torch", torch.__version__, "| torch_xla", torch_xla.__version__, flush=True)
```

Those two vars are left over from Kaggle's single-process TPU config; if present, PJRT
multiprocessing `xmp.spawn` mis-detects the topology and fails. Popping them (per the official
torch_xla Kaggle notebook) lets `xmp.spawn` discover all 8 chips itself.

### Spawning across all 8 chips (PJRT)

```python
xmp.spawn(_mp_fn, args=(cfg,), start_method="fork")   # NO nprocs => use ALL chips (8)
```

- **No `nprocs`** → `xmp.spawn` uses every chip. Passing `nprocs=8` is equivalent; passing `1` runs a
  single-core smoke.
- `start_method="fork"` is required on the Kaggle image.
- Inside `_mp_fn`, `device = xm.xla_device()`, `index` IS the replica's global ordinal (0 = master),
  and only the master writes logs/checkpoints.
- **memmap token streams are shared via the OS page cache** across the 8 forked replicas:
  `np.memmap(train.bin, dtype=np.uint16, mode="r")`. Each replica reads its own random windows from
  the same mapped file — the 8.0 GB `train.bin` is mapped once by the OS, not copied 8×.

---

## Effective batch, step time, total steps — the math

```
tokens_per_step = world(8) × batch_size(8) × max_seq_len(1024) × grad_accum(1)
                = 65,536 tokens/step
max_iters       = epochs(1.0) × (len(train_data) // tokens_per_step)
                = 4,001,020,617 // 65,536  ≈  61,050 steps  (run finished at iter 61,051)
```

- **train.bin = 4,001,020,617 tokens** (uint16); **val.bin = 20,217,236 tokens**. Both confirmed in
  the run logs.
- **Steady-state ~0.19 s/step** (v23 measured **0.189 s/step**: 4,551 steps in 858 s, freeze-free
  resumed session). Including periodic eval + checkpoints, v22's amortized rate was ~0.34 s/step early
  and ~0.51 s/step overall (the early periodic 1.2 GB saves inflate the average — see the freeze
  note).

### ⚠️ Which grad_accum the real run used — `grad_accum=1`, 65,536 tok/step

The `full` driver in `scripts/build_tpu_kernel.py` uses **`batch_size=8, grad_accum=1`**, giving
**65,536 tok/step** and **~61,050 steps** — this is the **TESTED config and what actually ran**
(the logs print `65,536 tok/step | 61,050 steps` and `params: 98,913,024`).

There is a tempting alternative — **batch 8 × grad_accum 8 = 524,288 tok/step → ~7,631 steps** — but
the `full` driver does **NOT** use it. The driver comment explicitly says
`grad_accum=1 (the TESTED config) -> 65,536 tok/step`. So:

| Config | tok/step | steps for 4B | Status |
|---|---|---|---|
| batch 8 × grad_accum **1** | **65,536** | **61,050** | ✅ **what ran** (v22 + v23) |
| batch 8 × grad_accum 8 | 524,288 | 7,631 | not used (would be a larger effective batch) |

Why grad_accum=1 on TPU: 8 chips already give a large all-reduced batch (65,536 tok), so there's no
need to accumulate micro-batches to reach a stable gradient. grad_accum stays 1 to keep the XLA graph
simple and cut it once per step.

> **Driver note (the `full` SECOND-pass config).** The committed `full` driver is parameterized as a
> *continued-pretraining* pass: `epochs=2.0`, `warm_start=True`, `resume_dir=/kaggle/input/v3gpt-ckpt`
> (the v22/v23 iter-61051 weights), `lr=3e-4` (0.5× the original 6e-4 peak, a gentle re-warm),
> `ckpt_interval=2500`, `max_runtime_s=28800` (8 h). The *original* 4B pass that produced the base
> model used `epochs=1.0` from scratch; the same script/driver shape was reused to optionally feed
> more epochs onto the converged weights.

### The two-session run (v22 → v23)

A single 4B pass exceeds one 8 h session, so it ran across two:

| Session | iters | outcome |
|---|---|---|
| **v22** | 0 → **56,500** | Hit the **8 h `max_runtime_s=28800`** graceful stop (`TIME LIMIT 28800s reached`). best val **3.7770**. |
| **v23** | 56,500 → **61,051** | Resumed from the mounted ckpt (`RESUMED ... at iter 56500`), finished. best val **3.7712**. |

Resume is automatic: `train_tpu.py` globs `/kaggle/input/**/ckpt.pt` and loads the mounted
previous-session checkpoint (the Kaggle mount path varies, so a fixed path can't be relied on — see
the cheatsheet's glob-resume row).

---

## HBM memory analysis — why batch 8 (and why v18 OOMed at batch 32)

The original `Config` default was `batch_size=32` (the GPU-tuned value). On TPU at batch 32 the run
**(v18)** crashed during XLA compile:

```
RuntimeError: XLA:TPU compile permanent error. Ran out of memory in memory space hbm.
Used 24.91G of 15.75G hbm. Exceeded hbm capacity by 9.17G.
```

**Root cause: `F.scaled_dot_product_attention` is NOT lowered to a fused flash kernel by XLA.** On
CUDA, SDPA dispatches to FlashAttention, which never materializes the full attention-score matrix. On
XLA, SDPA is lowered to plain ops that **materialize the full `[B·H, T, T]` score tensor**, and the
softmax/RMSNorm internals stay **fp32** even under bf16 autocast (RMSNorm explicitly upcasts with
`x.float()`; softmax accumulates in fp32). The HBM dump shows multiple **1.50 GB** and **1.95 GB**
score/`remat` allocations — those are the materialized attention scores.

- **batch 32** → ~**24.91 GB** required → exceeds the **15.75 GB** ceiling by 9.17 GB → OOM.
- **batch 8** → ~**5.7 GB** → fits comfortably. This is why the final config is `batch_size=8`.

**Flash-attention on TPU was deferred** (a speed/memory optimization, not needed at batch 8): the
`torch_xla` Pallas `flash_attention` wrapper would avoid materializing scores, but `head_dim=64`
(= 768/12) may need padding to 128 for the Pallas kernel, so it was left as future work.

> Cross-link: the 99M→123M weight-tying blowup (the *other* TPU-specific memory/param surprise) is its
> own story — see [`optimizations-cheatsheet.md`](./optimizations-cheatsheet.md) and
> [`parameter-count.md`](../01-architecture/parameter-count.md). v19's log shows the un-fixed
> `params: 123,489,024` before the on-device re-tie was added.

---

## The training loop on XLA (what's TPU-specific)

Everything below is in `train_tpu.py::_mp_fn`. The model is **byte-for-byte the same architecture** as
`train.py`; only the harness differs.

| Concern | TPU (`train_tpu.py`) | Why |
|---|---|---|
| Precision | `autocast(xla, bfloat16)`, no GradScaler | bf16-native |
| Optimizer step | `xm.optimizer_step(optimizer)` (all-reduces grads across 8 chips) | replicated data-parallel |
| Graph cut | **`xm.mark_step()` every step** | `xm.optimizer_step` does NOT issue an implicit mark_step (barrier=False); without it the XLA graph grows unbounded → step time grows linearly → host OOM → SIGTERM (the v19 death). |
| Checkpoint write | `xm.save(...)` (master-only, rendezvous-syncs replicas) | safe multi-replica write |
| Eval | accumulates loss **on-device**, `mark_step()` per eval iter, **exactly one `.item()` host-sync per split**, separate eval RNG (`seed + 7_000_000 + index`) | avoid host syncs that stall all chips |
| Cross-replica reductions | `xm.mesh_reduce(...)` for val-loss avg AND the time-stop flag | a flag decided identically on all 8 replicas can't deadlock a collective |
| No fused AdamW, no torch.compile | — | those are CUDA tricks; XLA already compiles the graph |

The **time-based graceful stop** uses `xm.mesh_reduce("time_stop", stop, max)` so all 8 replicas agree
on whether to stop *before* the 8 h wall — if one replica stopped and another kept going, the next
collective (all-reduce) would deadlock. On stop it writes the **full** `ckpt.pt` (resumable). The
**`best.pt`** is saved **light** (weights only, no optimizer state) for easy download/deploy.

Checkpoint sizes (verified on disk):

| File | Contents | Size |
|---|---|---|
| `ckpt.pt` | model + **optimizer (AdamW state)** + iter/best/patience | **~1.23 GB** (1,285,363,024 B) — resumable |
| `best.pt` (light) | model weights + config + counters, **no optimizer** | **~471 MB** (493,983,746 B) — deploy/download |

> The frequent 1.2 GB `ckpt.pt` writes to GCS-backed `/kaggle/working` caused the ~17–20 min freezes
> at `ckpt_interval=250`; raising it to **2500** eliminated them. Full story in the cheatsheet.
