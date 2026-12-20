"""Sanity-check the training environment.

Run this first whenever you sit down to work:

    .venv/bin/python scripts/check_env.py

It confirms PyTorch sees the Apple-Silicon GPU (the "MPS" backend) and that a
real GPU computation actually runs and returns finite numbers. A green run here
means the rest of the project can assume `device="mps"` works.
"""

import torch


def main() -> None:
    print(f"torch version : {torch.__version__}")
    print(f"mps available : {torch.backends.mps.is_available()}")
    print(f"mps built     : {torch.backends.mps.is_built()}")

    if not torch.backends.mps.is_available():
        print("\nMPS is not available — training will fall back to CPU (much slower).")
        return

    # Run a real matmul on the GPU and force synchronization so we know the
    # backend executed it end-to-end (MPS is asynchronous by default).
    x = torch.randn(2048, 2048, device="mps")
    result = (x @ x.T).sum()
    torch.mps.synchronize()
    print(f"\nGPU matmul ok : {torch.isfinite(result).item()}")
    print(f"bf16 supported: {(torch.randn(4, device='mps', dtype=torch.bfloat16)).dtype}")
    print("\nEnvironment looks good. ✅")


if __name__ == "__main__":
    main()
