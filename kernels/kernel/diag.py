# v3GPT TPU DIAGNOSTIC — isolates "is there a working TPU?" from the training code.
# No xmp.spawn, no model, no training. Bounded by an alarm so even a hang prints a log.
import os, sys, subprocess, importlib.util, signal, traceback
os.environ.setdefault("PJRT_DEVICE", "TPU")
print("=== DIAG START ===", flush=True)

if importlib.util.find_spec("torch_xla") is None:
    print("installing torch==2.9.0 + torch_xla[tpu]==2.9.0 ...", flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                    "torch==2.9.0", "torch_xla[tpu]==2.9.0",
                    "-f", "https://storage.googleapis.com/libtpu-releases/index.html"], check=True)

import torch, torch_xla
import torch_xla.runtime as xr
import torch_xla.core.xla_model as xm
print("torch", torch.__version__, "| torch_xla", torch_xla.__version__, flush=True)
print("PJRT_DEVICE env =", os.environ.get("PJRT_DEVICE"), flush=True)

def _timeout(signum, frame):
    print("!!! DEVICE STEP TIMED OUT — TPU not responding / not provisioned", flush=True)
    sys.exit(2)
signal.signal(signal.SIGALRM, _timeout)

# 1) how many accelerator devices does the runtime see?
signal.alarm(90)
try:
    print("global_runtime_device_count =", xr.global_runtime_device_count(), flush=True)
except Exception:
    traceback.print_exc()
signal.alarm(0)

# 2) acquire a device and run ONE trivial op (compiles a tiny graph; proves compute works)
signal.alarm(90)
try:
    dev = torch_xla.device()
    print("device =", dev, flush=True)
    t = torch.ones(4, 4).to(dev)
    r = (t @ t).sum()
    xm.mark_step()
    print("on-device matmul result =", r.item(), "(expect 64.0)", flush=True)
except Exception:
    traceback.print_exc()
signal.alarm(0)

# 3) data integrity — confirm train.bin uploaded fully (~4.00B tokens)
try:
    import numpy as np
    a = np.memmap("/kaggle/input/v3gpt-data/train.bin", dtype=np.uint16, mode="r")
    v = np.memmap("/kaggle/input/v3gpt-data/val.bin", dtype=np.uint16, mode="r")
    print(f"train.bin = {len(a):,} tok (~{len(a)/1e9:.2f}B) | val.bin = {len(v):,} tok", flush=True)
    print("max id sample =", int(a[:1_000_000].max()), "(expect <32000)", flush=True)
except Exception:
    traceback.print_exc()

print("=== DIAG DONE ===", flush=True)
