# v3GPT BATCH TPU HARDWARE CHECK — is there an actual TPU in a CLI/commit kernel, or not?
# Pure OS inspection: no torch_xla, no install, no init. Seconds to run.
import os, subprocess, glob

def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15).stdout.strip()
    except Exception as e:
        return f"<err {e}>"

print("=== BATCH TPU HARDWARE CHECK ===", flush=True)

print("\n[1] TPU device files (a real TPU exposes /dev/accel* or /dev/vfio):", flush=True)
print("  /dev/accel* :", glob.glob("/dev/accel*") or "NONE", flush=True)
print("  /dev/vfio*  :", glob.glob("/dev/vfio*") or "NONE", flush=True)
print("  ls /dev | grep -iE accel/tpu/vfio:", sh("ls /dev | grep -iE 'accel|tpu|vfio' || echo NONE"), flush=True)

print("\n[2] PCI devices mentioning Google/TPU/coprocessor:", flush=True)
print(" ", sh("lspci 2>/dev/null | grep -iE 'google|tpu|coprocess|accelerator' || echo 'none / lspci unavailable'"), flush=True)

print("\n[3] Is the GCP metadata server reachable? (this is what libtpu needs)", flush=True)
print("  curl metadata (3s timeout):", flush=True)
print(" ", sh("curl -s -m 3 -H 'Metadata-Flavor: Google' http://metadata.google.internal/computeMetadata/v1/instance/attributes/ 2>&1 | head -5 || echo UNREACHABLE"), flush=True)

print("\n[4] TPU/PJRT/CLOUD/libtpu env vars Kaggle actually set:", flush=True)
hits = {k: v for k, v in os.environ.items()
        if any(t in k.upper() for t in ("TPU", "PJRT", "XLA", "CLOUD", "ACCEL", "LIBTPU"))}
print("  ", hits or "NONE", flush=True)

print("\n[5] Is torch_xla preinstalled (like a real TPU VM has)?", flush=True)
print("  pip show torch_xla:", sh("pip show torch_xla 2>/dev/null | head -2 || echo 'NOT installed'"), flush=True)
print("  torch preinstalled:", sh("python -c 'import torch; print(torch.__version__)' 2>&1"), flush=True)

print("\n[6] Kaggle accelerator hints:", flush=True)
print("  KAGGLE_* env:", {k: v for k, v in os.environ.items() if k.startswith("KAGGLE")}, flush=True)

print("\n[7] GPU check (control: does batch attach a GPU when asked?):", flush=True)
print("  /dev/nvidia* :", glob.glob("/dev/nvidia*") or "NONE", flush=True)
print("  nvidia-smi   :", sh("nvidia-smi --query-gpu=name --format=csv,noheader 2>&1 | head -3 || echo NONE"), flush=True)
print("  torch.cuda   :", sh("python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.device_count())' 2>&1"), flush=True)

print("\n=== HARDWARE CHECK DONE ===", flush=True)
