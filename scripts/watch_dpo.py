"""Watch the v3gpt-dpo kernel: poll status, on COMPLETE pull output (with retries),
print the val_nll/rdiff curve + snapshot list. Healthy = val_nll stays flat near iter-0;
collapse = val_nll climbs (hard-stop guards at 1.30x). Background; re-invokes on exit."""
import os, sys, time, subprocess, glob

KAGGLE = "/Users/vermarjun/Desktop/v3GPT/.venv/bin/kaggle"
SLUG = "vermarjun/v3gpt-dpo"
OUT = "/tmp/dpo3"
os.makedirs(OUT, exist_ok=True)

def status():
    r = subprocess.run([KAGGLE, "kernels", "status", SLUG], capture_output=True, text=True)
    return (r.stdout + r.stderr).strip()

# --- poll until terminal ---
deadline = time.time() + 45 * 60
last = ""
while time.time() < deadline:
    s = status()
    if s != last:
        print(f"[{time.strftime('%H:%M:%S')}] {s}", flush=True); last = s
    if "COMPLETE" in s or "ERROR" in s or "CANCEL" in s:
        break
    time.sleep(30)
else:
    print("!! watcher timed out after 45min — check kaggle manually", flush=True); sys.exit(1)

if "ERROR" in s or "CANCEL" in s:
    print(f"!! kernel did not complete: {s}", flush=True)

# --- pull output, retrying (large multi-snapshot download is flaky) ---
ok = False
for attempt in range(1, 6):
    print(f"\n--- download attempt {attempt} ---", flush=True)
    r = subprocess.run([KAGGLE, "kernels", "output", SLUG, "-p", OUT],
                       capture_output=True, text=True)
    print((r.stdout + r.stderr)[-800:], flush=True)
    if glob.glob(f"{OUT}/dpo_log.csv") or glob.glob(f"{OUT}/*.pt"):
        ok = True
        # if csv present but pts missing, keep retrying for the heavy files
        if glob.glob(f"{OUT}/ckpt.pt"):
            break
    time.sleep(10)

print("\n===== val_nll / rdiff curve (dpo_log.csv) =====", flush=True)
csv = f"{OUT}/dpo_log.csv"
if os.path.exists(csv):
    with open(csv) as f:
        print(f.read(), flush=True)
else:
    print("(no csv — see kernel log)", flush=True)

print("===== kernel log tail =====", flush=True)
logs = glob.glob(f"{OUT}/*.log")
if logs:
    with open(logs[0]) as f:
        print("".join(f.readlines()[-40:]), flush=True)

print("===== snapshots on disk =====", flush=True)
for p in sorted(glob.glob(f"{OUT}/*.pt")):
    print(f"  {os.path.getsize(p)/1e6:7.1f} MB  {p}", flush=True)

print("\n[WATCHER DONE]", flush=True)
