"""Assemble the Kaggle TPU kernel from train_tpu.py.

Kaggle TPU VM (identity-verified account) ships torch_xla PREINSTALLED and the TPU fully
configured, so the kernel does NOT pip-install anything — it just removes the two env vars
that break PJRT multiprocessing spawn (per the official torch_xla Kaggle notebook), then runs
train_tpu.py's model+harness across all 8 chips. train_tpu.py stays the single source of truth.

    python scripts/build_tpu_kernel.py smoke   # -> kernels/kernel/v3gpt_tpu_kernel.py (smoke driver)
    python scripts/build_tpu_kernel.py full    # -> kernels/kernel/v3gpt_tpu_kernel.py (full driver)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
phase = sys.argv[1] if len(sys.argv) > 1 else "smoke"
assert phase in ("smoke", "full", "sft", "sftv2", "sftv3", "sftv4", "sftv4_2", "sftv4_3"), "phase must be one of: smoke, full, sft, sftv2, sftv3, sftv4, sftv4_2, sftv4_3"

src = (ROOT / "train_tpu.py").read_text().splitlines()
start = next(i for i, l in enumerate(src) if l.startswith("import math"))
end = next(i for i, l in enumerate(src) if l.startswith("if __name__"))
body = "\n".join(src[start:end]).rstrip()

BOOTSTRAP = '''# v3GPT TPU training kernel — AUTO-GENERATED from train_tpu.py (do not hand-edit)
# Phase: {phase}
# Kaggle TPU VM: torch_xla is PREINSTALLED and the TPU configured (identity-verified account).
# Do NOT pip-install torch_xla (it would clobber the working stack). Only remove the two env
# vars that break PJRT multiprocessing spawn (per the official torch_xla Kaggle notebook).
import os
os.environ.pop("TPU_PROCESS_ADDRESSES", None)
os.environ.pop("CLOUD_TPU_TASK_ID", None)
import torch, torch_xla
print("torch", torch.__version__, "| torch_xla", torch_xla.__version__, flush=True)

'''.format(phase=phase)

DRIVERS = {
    "smoke": '''

# ===== DRIVER: smoke — REAL 100M, all 8 chips, 30 steps. Verifies the 3 gates + eval + checkpoint:
#   (1) re-tie -> params == 98,913,024   (2) FLAT step time (mark_step fix)   (3) no OOM at batch 8
#   eval runs at iter 0/15/30; checkpoint saved at 15/30 (exercises estimate_loss + xm.save). =====
if __name__ == "__main__":
    cfg = Config(smoke_steps=30, eval_iters=5, eval_interval=15, ckpt_interval=15,
                 batch_size=8, grad_accum=1)
    launch(cfg=cfg, watchdog_s=1800)
''',
    "full": '''

# ===== DRIVER: full run — 100M, all 8 chips. grad_accum=1 (the TESTED config) -> 65,536 tok/step.
#   Frequent checkpoints + time-based graceful stop guard against the session wall; resume_dir is
#   the previous session's checkpoint mounted as a dataset input. =====
if __name__ == "__main__":
    cfg = Config(epochs=2.0, batch_size=8, grad_accum=1,        # 2 MORE epochs -> 122,100 steps (~6.5h/1 session)
                 lr=3e-4, min_lr=3e-5, warmup_iters=300,        # RE-WARM at 0.5x original peak: gentle restart
                 warm_start=True,                               # on converged weights (load weights only, iter 0)
                 eval_interval=500, eval_iters=20, ckpt_interval=2500,  # ckpt_interval=2500 = the freeze fix
                 early_stop_patience=100,
                 max_runtime_s=28800,                           # graceful stop at 8h (under the session cap)
                 resume_dir="/kaggle/input/v3gpt-ckpt")         # warm-start source: v22/v23 iter-61051 weights
    launch(cfg=cfg)
''',
    "sft": '''

# ===== DRIVER: SFT v1 — warm-start the pretrained base, finetune on Reddit-persona chat pairs.
#   Data: <|user|>{prompt}<|assistant|>{response}<|endoftext|> flat token stream (pack_sft.py),
#   ~5.5M tok / 132,717 pairs. NO loss masking in v1 (trains on full sequence, by design).
#   Warm-start WEIGHTS from /kaggle/input/v3gpt-ckpt (pretrained base), fresh optimizer + LR, iter 0. =====
if __name__ == "__main__":
    cfg = Config(epochs=3.0, batch_size=4, grad_accum=1,        # 32,768 tok/step -> ~504 steps (~5 min compute)
                 lr=5e-5, min_lr=5e-6, warmup_iters=20,         # SFT LR ~12x below pretrain peak: adapt, don't wreck
                 warm_start=True,                               # load base WEIGHTS only (fresh optimizer, iter 0)
                 data_dir="/kaggle/input/v3gpt-sft-v1",         # SFT chat data (globs for train.bin if path differs)
                 eval_interval=25, eval_iters=20, ckpt_interval=200,
                 early_stop_patience=100, max_runtime_s=28800,  # short run; time-stop won't trigger
                 resume_dir="/kaggle/input/v3gpt-ckpt")         # warm-start source = pretrained base weights
    launch(cfg=cfg)
''',
    "sftv2": '''

# ===== DRIVER: SFT v2 — multi-turn chad, LOSS-MASKED (response-only; train_mask.bin auto-detected).
#   ~3.43M tok / 19,821 convos. Warm-start WEIGHTS from whichever single ckpt.pt is mounted (base for
#   the base->v2 run, v1-SFT for the v1->v2 run); fresh optimizer + LR, iter 0. A/B = identical config,
#   only the mounted warm-start dataset differs (resume_dir="" -> glob finds the one mounted ckpt.pt). =====
if __name__ == "__main__":
    cfg = Config(epochs=3.0, batch_size=4, grad_accum=1,        # 32,768 tok/step -> ~312 steps (~3 min compute)
                 lr=5e-5, min_lr=5e-6, warmup_iters=20,         # same SFT LR as v1 -> fair A/B
                 warm_start=True,                               # load mounted ckpt WEIGHTS only, fresh optimizer
                 data_dir="/kaggle/input/v3gpt-sft-v2",         # globs for train.bin if mount path differs
                 eval_interval=25, eval_iters=20, ckpt_interval=200,
                 early_stop_patience=100, max_runtime_s=28800,
                 resume_dir="")                                 # warm-start source = the one mounted ckpt.pt (glob)
    launch(cfg=cfg)
''',
    "sftv3": '''

# ===== DRIVER: SFT v3 — multi-turn, LOSS-MASKED, ~512k records / 24.3M tok (492k csv + 21k roast).
#   Warm-start WEIGHTS from whichever single ckpt.pt is mounted (base for base->v3, v1-SFT for v1->v3);
#   fresh optimizer + LR, iter 0. A/B = identical config, only the mounted warm-start dataset differs. =====
if __name__ == "__main__":
    cfg = Config(epochs=3.0, batch_size=4, grad_accum=1,        # 32,768 tok/step -> ~2,226 steps (~8 min)
                 lr=5e-5, min_lr=5e-6, warmup_iters=50,         # same SFT LR as v1/v2 -> fair comparison
                 warm_start=True,                               # load mounted ckpt WEIGHTS only, fresh optimizer
                 data_dir="/kaggle/input/v3gpt-sft-v3",         # globs for train.bin if mount path differs
                 eval_interval=100, eval_iters=20, ckpt_interval=1000,
                 early_stop_patience=100, max_runtime_s=28800,
                 resume_dir="")                                 # warm-start source = the one mounted ckpt.pt (glob)
    launch(cfg=cfg)
''',
    "sftv4": '''

# ===== DRIVER: SFT v4 — chad + tools (gif/calc), multi-turn, LOSS-MASKED (incl. <result> masked).
#   53k convos / 1.75M tok (distill 35k + convo 12k + calc 6k). Warm-start the BASE (the one ckpt.pt
#   mounted); fresh optimizer + LR, iter 0. TINY data -> few steps + val early-stop to avoid overfit. =====
if __name__ == "__main__":
    cfg = Config(epochs=3.0, batch_size=4, grad_accum=1,        # 32,768 tok/step -> ~159 steps (1-2 min on TPU)
                 lr=5e-5, min_lr=5e-6, warmup_iters=10,         # tiny run -> short warmup
                 warm_start=True,                               # load base WEIGHTS only, fresh optimizer (iter 0)
                 data_dir="/kaggle/input/v3gpt-sft-v4",         # globs for train.bin if mount path differs
                 eval_interval=10, eval_iters=20, ckpt_interval=100,  # >=1 mid-run save; 2 saves => no writeback freeze
                 early_stop_patience=6,                         # tiny data overfits -> rely on val early-stop
                 max_runtime_s=28800,
                 resume_dir="")                                 # warm-start source = the one mounted ckpt.pt (glob)
    launch(cfg=cfg)
''',
    "sftv4_2": '''

# ===== DRIVER: SFT v4_2 — like v4 but REDUCED reddit (distill 8k vs 35k), manners-heavier for better
#   instruction-following. 24.5k convos / 0.91M tok, same tools (gif/calc), loss-masked. Warm-start BASE. =====
if __name__ == "__main__":
    cfg = Config(epochs=3.0, batch_size=4, grad_accum=1,        # 32,768 tok/step -> ~81 steps (<1 min on TPU)
                 lr=5e-5, min_lr=5e-6, warmup_iters=10,
                 warm_start=True,                               # load base WEIGHTS only, fresh optimizer (iter 0)
                 data_dir="/kaggle/input/v3gpt-sft-v4-2",       # globs for train.bin if mount path differs
                 eval_interval=10, eval_iters=20, ckpt_interval=50,   # 50 (not 100): >=1 save in an ~81-step run
                 early_stop_patience=6, max_runtime_s=28800,
                 resume_dir="")                                 # warm-start source = the one mounted ckpt.pt (glob)
    launch(cfg=cfg)
''',
    "sftv4_3": '''

# ===== DRIVER: SFT v4_3 — FINAL — 90k synthetic blend (distill 35k + convo 24k + calc 15k + mt_wholesome
#   3.4k + mt_banter 15k = the relevance lever). 4.14M tok, multi-turn, LOSS-MASKED. Warm-start BASE.
#   5 EPOCHS per user request; early-stop OFF so it runs the full 5 — best.pt auto-keeps the lowest-val
#   checkpoint, so even if it overfits late, the deployed model is the optimum (report which iter it lands). =====
if __name__ == "__main__":
    cfg = Config(epochs=5.0, batch_size=4, grad_accum=1,        # 32,768 tok/step -> ~630 steps (~few min on TPU)
                 lr=5e-5, min_lr=5e-6, warmup_iters=20,
                 warm_start=True,                               # load base WEIGHTS only, fresh optimizer (iter 0)
                 data_dir="/kaggle/input/v3gpt-sft-v4-3",       # globs for train.bin if mount path differs
                 eval_interval=25, eval_iters=20, ckpt_interval=250,
                 early_stop_patience=1000,                      # OFF: run all 5 epochs; best.pt guards overfit
                 max_runtime_s=28800,
                 resume_dir="")                                 # warm-start source = the one mounted ckpt.pt (glob)
    launch(cfg=cfg)
''',
}

out = ROOT / "kernel"
out.mkdir(exist_ok=True)
kernel_file = out / "v3gpt_tpu_kernel.py"
kernel_file.write_text(BOOTSTRAP + body + DRIVERS[phase] + "\n")
print(f"wrote {kernel_file.relative_to(ROOT)} ({phase}) — {len(kernel_file.read_text().splitlines())} lines")
