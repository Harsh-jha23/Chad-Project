# 06 · Compute — Optimizations Cheatsheet

> Every compute optimization in v3GPT's training stack, the **exact bug/symptom it fixed**, and
> **where it lives in code**. Most of these correspond to a real crash that happened on the way to a
> working run (v18 OOM → v19 SIGTERM → v22 freeze → v22/v23 clean finish). Scannable on purpose.

Source files: `train_tpu.py` (XLA), `train.py` (CUDA), `scripts/build_tpu_kernel.py` (TPU drivers),
`scripts/build_gpu_kernel.py` (GPU drivers), `kernel*/kernel-metadata.json` (hardware).

---

## TPU (PyTorch/XLA) — the 5 that made it work

| # | Optimization | Bug / symptom it fixed | Where in code |
|---|---|---|---|
| **a** | **Re-tie `lm_head.weight = tok_emb.weight` AFTER `.to(device)`** (and after `load_state_dict`; build the optimizer AFTER the re-tie) | `.to('xla')` copies each param to a fresh tensor and **drops the Python weight-tying alias** (pytorch/xla **#2719**) → `lm_head` becomes a **separate 24,576,000-param matrix** (= 32000×768) → model balloons **98,913,024 → 123,489,024** (~99M → ~123M). v19's log shows the un-fixed `params: 123,489,024`. | `train_tpu.py::_mp_fn` — re-tie right after `Transformer(cfg).to(device)`; `assert model.lm_head.weight is model.tok_emb.weight`; optimizer built from the re-tied params. |
| **b** | **`xm.mark_step()` EVERY step** | `xm.optimizer_step` does **NOT** issue an implicit `mark_step` (barrier=False). Without an explicit cut, the **XLA graph never closes** → per-step time grows **linearly** (v19: 14.4 → 39 → 82 → 142 → 221 s) → host-RAM fills with the growing graph → **SIGTERM / `BrokenProcessPool`** (the **v19 death**). | `train_tpu.py::_mp_fn` — `xm.mark_step()` after every optimizer step ("THE v19 fix"); eval also `mark_step()`s per iter. |
| **c** | **`ckpt_interval` 250 → 2500** | A **1.2 GB** full `ckpt.pt` written every ~47 s to **GCS-backed `/kaggle/working`** buffered dirty pages until the kernel forced a **synchronous writeback that froze all 8 replicas ~17–20 min** every ~2,900 steps (the **v22 freeze**). At 2500 the dirty backlog never reaches the writeback ceiling → **ZERO freezes**. | `scripts/build_tpu_kernel.py` `DRIVERS['full']` (`ckpt_interval=2500`) — **the fix lives in the driver, not `train_tpu.py`**. |
| **d** | **Drop batch 32 → batch 8 (HBM fit)** | `F.scaled_dot_product_attention` is **not** lowered to a fused flash kernel by XLA → it **materializes the full `[B·H,T,T]` score matrix in fp32** (RMSNorm/softmax internals stay fp32 under bf16 autocast) → **24.91 GB at batch 32**, exceeding the **15.75 GB** HBM ceiling by 9.17 GB → **v18 OOM**. Batch 8 ≈ **5.7 GB**, fits. | `train_tpu.py` `Config.batch_size`; `build_tpu_kernel.py` `full` sets `batch_size=8`. Flash-attn (torch_xla Pallas wrapper; head_dim 64 may need pad-to-128) **deferred**. |
| **e** | **`xm.mesh_reduce` time-based graceful stop** | A naive per-replica time check could stop **one** replica while others keep going → the next all-reduce **deadlocks**. `mesh_reduce("time_stop", stop, max)` makes the stop decision **identical across all 8 replicas** → no divergent control flow → no collective deadlock. Lets the run checkpoint + stop **before** the 8 h session wall. | `train_tpu.py::_mp_fn` — `stop = xm.mesh_reduce("time_stop", stop, max)`; val-loss avg also via `mesh_reduce`. Driver sets `max_runtime_s=28800`. |

---

## TPU — checkpoint, resume, eval, data-sharing

| Optimization | What it fixed / enabled | Where in code |
|---|---|---|
| **Light vs full checkpoint** | `best.pt` saved **weights-only** (no optimizer) → **~471 MB** deployable model, vs the **~1.23 GB** full `ckpt.pt` (model + AdamW state, resumable). Smaller download, and fewer big dirty-page writes. | `train_tpu.py::save(name, light=False)` — `light=True` for `best.pt`, full for `ckpt.pt`. |
| **`xm.save` master-only write** | Naive `torch.save` from 8 replicas would race/corrupt the file. `xm.save` writes from the **master only** and rendezvous-syncs all replicas, moving tensors off-TPU safely. | `train_tpu.py::save` → `xm.save(blob, ...)`. |
| **Daemon watchdog `Timer`** | A hung smoke run could burn the whole TPU session. A **daemon** `threading.Timer(watchdog_s, os._exit)` force-exits after N seconds (smoke only); `daemon=True` so it never keeps the process alive past a normal finish. | `train_tpu.py::launch(watchdog_s=...)`; `build_tpu_kernel.py` smoke driver sets `watchdog_s=1800`. |
| **Glob cross-session resume** | The Kaggle **mount path varies** (`/kaggle/input/<slug>` vs `/kaggle/input/datasets/<owner>/<slug>`), so a hardcoded resume path silently restarts from scratch. Globbing **`/kaggle/input/**/ckpt.pt`** (and `**/train.bin` for data) guarantees the previous-session checkpoint is found. Own `out_dir/ckpt.pt` always wins (full resume of an interrupted run). | `train_tpu.py::_mp_fn` resume-candidate list + `glob.glob(..., recursive=True)`. Same pattern in `train.py`. |
| **memmap token streams shared via OS page cache** | 8 forked replicas each need the 8.0 GB `train.bin`. `np.memmap(..., mode="r")` maps the file **read-only**; the OS page cache serves all 8 forks from **one** mapping instead of 8 copies → no 64 GB host-RAM blowup. | `train_tpu.py::_mp_fn` — `np.memmap(train.bin, dtype=np.uint16, mode="r")`; per-replica random windows. |
| **On-device eval accumulation + single host sync** | `.item()` forces a host↔TPU sync that stalls all chips. Eval accumulates loss **on-device** (`tot = tot + loss.detach()`), `mark_step()`s per iter, and does **exactly one `.item()` per split** → minimal host syncs. Separate eval RNG (`seed + 7_000_000 + index`) so eval never perturbs the train RNG stream. | `train_tpu.py::estimate_loss`. |
| **bf16 autocast, no GradScaler** | TPUs are bf16-native (fp32 exponent range) → no underflow → **no GradScaler** (unlike the GPU's fp16 path). | `train_tpu.py` — `autocast(device_type="xla", dtype=torch.bfloat16)`. |
| **No fused AdamW / no torch.compile on TPU** | Those are CUDA-only tricks; on XLA the compiler already fuses/optimizes the graph, so adding them is pointless (or breaks). | `train_tpu.py` deliberately omits both (plain `AdamW`, no `compile`). |

---

## GPU (CUDA) — speed + the hardware gotcha

| Optimization | What it fixed / enabled | Where in code |
|---|---|---|
| **`machine_shape: "NvidiaTeslaT4"` pin** | Without it, Kaggle may assign a **P100 (sm_60)** that the bundled PyTorch wasn't built for → **`no kernel image is available`** on every CUDA op. Pinning a **T4 (sm_75)** avoids it. | `kernels/kernel_gpu_v3_base/kernel-metadata.json`, `kernels/kernel_gpu_v3_v1cont/kernel-metadata.json`. |
| **fp16 autocast + GradScaler** | Kaggle T4/P100 have no usable bf16. fp16's narrow exponent range underflows small grads → `GradScaler` scales loss up pre-backward, grads down post-backward (with `unscale_` before grad-clip). | `train.py::main` — `autocast(cuda, float16)`, `GradScaler`, `scaler.unscale_/step/update`. |
| **Fused AdamW** | Single fused CUDA kernel for the optimizer step (faster than the Python/elementwise path). | `train.py` — `AdamW(..., fused=(device=="cuda"))`. |
| **torch.compile (CUDA only)** | ~1.5–2× speedup by compiling the graph; kept the un-compiled `raw_model` for checkpoint saving so the state_dict keys stay clean. | `train.py` — `torch.compile(model)` when `compile_model and device=="cuda"`. |
| **pin_memory + non_blocking H2D + prefetch** | Pinned host buffers let the host→device copy overlap GPU compute; the loop prefetches the **next** batch while the GPU works on the current one. | `train.py::get_batch` — `x.pin_memory().to(device, non_blocking=True)`; loop fetches next batch inside the grad-accum loop. |
| **TF32 for fp32 matmuls** | Speeds any residual fp32 matmuls on Ampere+/Turing without precision loss that matters here. | `train.py` — `torch.set_float32_matmul_precision("high")`. |
| **SFT v3 batch 4 (not 16) on T4** | Same SDPA-materializes-scores issue as the TPU OOM: batch 16 OOMs the T4 (~14.5 GB). **batch 4 × grad_accum 8** keeps the 32-seq effective batch while fitting memory. | `build_gpu_kernel.py` `sftv3` driver (`batch_size=4, grad_accum=8`). |

---

## Cross-cutting / both platforms

| Optimization | What it fixed / enabled | Where |
|---|---|---|
| **`machine_shape` is the real hardware lever** | There is **no `enable_tpu` field**; `machine_shape` (`"TpuV5E8"` / `"NvidiaTeslaT4"`) is what actually requests the accelerator. Wrong/missing value → silent CPU fallback (TPU, unverified account) or wrong-GPU crash (P100). | all `kernel*/kernel-metadata.json`. |
| **Single-file kernel from one source of truth** | Build scripts slice the model+harness out of `train_tpu.py` / `train.py` and append a per-run driver → one self-contained `*_kernel.py` to push, no drift between local and Kaggle code. | `scripts/build_tpu_kernel.py`, `scripts/build_gpu_kernel.py`. |
| **Smoke driver = pre-flight verification gate** | A 30-step (TPU) / 20-step (GPU) real-model run verifies re-tie (params==98,913,024), flat step-time, and no-OOM **before** burning a multi-hour `full` push. | `build_tpu_kernel.py` `smoke`, `build_gpu_kernel.py` `smoke`. |
| **warm_start + loss-mask + glob-resume ported GPU↔TPU** | The CUDA SFT path reuses the exact warm-start (weights-only, fresh optimizer, iter 0), loss-masking (`train_mask.bin` → `-100` ignore_index), and glob-resume logic from `train_tpu.py`, so GPU and TPU SFT runs are directly comparable. | `train.py` mirrors `train_tpu.py`. |
| **NEVER train on local MPS** | 100M fp32 batch-8 + AdamW + warm-start ckpt **exhausted Mac unified memory, nearly crashed it**. MPS = tokenizer training + inference only. | rule, not code; `train.py` MPS branch runs fp32-no-AMP (the blowup path). |
| **1 concurrent TPU session** | A 2nd TPU push errors `Maximum batch TPU session count of 1 reached` and **orphans the slug** — must wait for the first to finish. | Kaggle free-tier limit. |
