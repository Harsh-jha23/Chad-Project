"""Build kernels/kernel_dpo/v3gpt_dpo_kernel.py from train_dpo.py by swapping the __main__ block
for the Kaggle entrypoint. Keeps the file in sync with the panel-refined trainer.
Run from repo root: ./.venv/bin/python scripts/build_dpo_kernel.py"""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "train_dpo.py")
DST = os.path.join(ROOT, "kernel_dpo", "v3gpt_dpo_kernel.py")

with open(SRC, encoding="utf-8") as f:
    code = f.read()

marker = 'if __name__ == "__main__":'
head = code[: code.index(marker)]

kaggle_main = '''if __name__ == "__main__":
    # ===== panel-refined RPO recipe (last DPO effort) =====
    # Loss = cDPO(beta*margin, label_smooth) + lambda_nll * NLL(chosen), all LENGTH-NORMALIZED (per-token mean).
    #   - length-norm kills the length-hacking shortcut (rejected was ~3-4 words longer)
    #   - NLL anchor blocks the gibberish-margin collapse AND installs the savage chosen text
    #   - cDPO label-smoothing absorbs noisy/mislabeled generated pairs
    #   - calc pairs dropped (different objective), <gif> tags stripped (confound)
    # WATCH val_nll: must stay near its iter-0 value (~SFT loss). Snapshots save ONLY while coherent
    #   (val_nll < 1.15x start); hard-stop fires if val_nll > 1.30x start (the old +19 collapse).
    # 2 epochs (not 1): the NLL anchor makes dynamics stable/SFT-like, so over-optimization is unlikely;
    #   6 coherence-gated snapshots span the trajectory and we pick the sweet spot by a GENERATION JUDGE,
    #   never by reward/acc/rdiff and never the final ckpt blindly.
    cfg = DPOConfig(out_dir="/kaggle/working/dpo_out", epochs=2.0, n_snapshots=6)
    main(cfg)
'''

with open(DST, "w", encoding="utf-8") as f:
    f.write(head + kaggle_main)

print(f"wrote {DST} ({os.path.getsize(DST):,} bytes)")
