"""Assemble the Kaggle GPU kernel from train.py (CUDA is preinstalled — no bootstrap).

train.py is already the CUDA training script; this just wraps its model+harness with a
driver that points at the Kaggle dataset and picks smoke (20 steps) vs full.

    python scripts/build_gpu_kernel.py smoke   # -> kernels/kernel_gpu/v3gpt_gpu_kernel.py
    python scripts/build_gpu_kernel.py full
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
phase = sys.argv[1] if len(sys.argv) > 1 else "smoke"
assert phase in ("smoke", "full", "sftv2", "sftv3")

src = (ROOT / "train.py").read_text().splitlines()
start = next(i for i, l in enumerate(src) if l.startswith("import math"))
end = next(i for i, l in enumerate(src) if l.startswith("if __name__"))
body = "\n".join(src[start:end]).rstrip()

DATA = "/kaggle/input/datasets/vermarjun/v3gpt-data"
DRIVERS = {
    "smoke": f'''

# ===== DRIVER: GPU smoke — 20 steps, no torch.compile, validate loss falls + s/step =====
if __name__ == "__main__":
    cfg = Config(data_dir="{DATA}", out_dir="/kaggle/working/out",
                 max_steps=20, eval_interval=1000, eval_iters=20,
                 batch_size=16, grad_accum=1, compile_model=False)
    main(cfg)
''',
    "full": f'''

# ===== DRIVER: full run — single Kaggle GPU, resume across 9h sessions via out/ckpt.pt =====
if __name__ == "__main__":
    cfg = Config(data_dir="{DATA}", out_dir="/kaggle/working/out",
                 epochs=0.5,                      # ~2B tokens (Chinchilla-optimal for 100M)
                 batch_size=16, grad_accum=32,    # eff batch ~0.5M tokens
                 compile_model=True)
    main(cfg)
''',
    "sftv2": '''

# ===== DRIVER: GPU SFT v2 (v1->v2) — multi-turn chad, LOSS-MASKED (train_mask.bin auto-detected),
#   warm-start the v1-SFT model (the one ckpt.pt mounted). Single GPU; eff batch 16*2=32 seqs
#   (32,768 tok/step) -> ~312 steps, matching the TPU A/B config. compile off (3-min run). =====
if __name__ == "__main__":
    cfg = Config(data_dir="/kaggle/input/v3gpt-sft-v2", out_dir="/kaggle/working/out",
                 epochs=3.0, batch_size=16, grad_accum=2,     # 32,768 tok/step -> ~312 steps
                 lr=5e-5, min_lr=5e-6, warmup_iters=20,
                 warm_start=True, resume_dir="",              # glob finds the mounted v1-SFT ckpt.pt
                 eval_interval=25, eval_iters=20, ckpt_interval=200,
                 early_stop_patience=100, compile_model=False)
    main(cfg)
''',
    "sftv3": '''

# ===== DRIVER: GPU SFT v3 — multi-turn, LOSS-MASKED, ~512k records / 24.3M tok (492k csv + 21k roast).
#   Warm-start the one ckpt.pt mounted (base for base->v3, v1-SFT for v1->v3). Single GPU;
#   eff batch 16*2=32 seqs (32,768 tok/step) -> ~2,226 steps, matching the TPU A/B config. =====
if __name__ == "__main__":
    cfg = Config(data_dir="/kaggle/input/v3gpt-sft-v3", out_dir="/kaggle/working/out",
                 epochs=3.0, batch_size=4, grad_accum=8,      # 4*8=32 seqs = 32,768 tok/step -> ~2,226 steps
                 lr=5e-5, min_lr=5e-6, warmup_iters=50,       # batch 4 (not 16): T4 sm_75 has no flash-attn,
                 warm_start=True, resume_dir="",              # SDPA materializes scores -> batch 16 OOMs 14.5GB
                 eval_interval=100, eval_iters=20, ckpt_interval=1000,
                 early_stop_patience=100, compile_model=False)
    main(cfg)
''',
}

out = ROOT / "kernel_gpu"
out.mkdir(exist_ok=True)
(out / "v3gpt_gpu_kernel.py").write_text(body + DRIVERS[phase] + "\n")
print(f"wrote kernels/kernel_gpu/v3gpt_gpu_kernel.py ({phase})")
