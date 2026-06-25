"""CPU-FORCED smoke for train_dpo.py. Verifies: data-clean (drop calc + strip gif),
length-norm logps, cDPO+RPO loss finite, periodic coherent snapshots, no crash.
Tiny subset + few iters so it runs on CPU in ~1-2 min (inference-level memory)."""
import torch
# force CPU — NEVER train on local MPS
torch.cuda.is_available = lambda: False
torch.backends.mps.is_available = lambda: False

import train_dpo as T

_orig = T._tok_pairs
def _tiny(cfg, tok):
    out = _orig(cfg, tok)
    return out[:60]                     # 60 pairs -> ~14 steps at bs4 / epochs frac below
T._tok_pairs = _tiny

cfg = T.DPOConfig(
    out_dir="/tmp/dpo_smoke",
    batch_size=4,
    grad_accum=2,
    val_n=12,
    eval_interval=2,
    n_snapshots=2,
    epochs=1.0,                         # 48 train / 4 = 12 steps
)
T.main(cfg)
print("\nSMOKE OK")
