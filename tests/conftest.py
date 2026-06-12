"""Shared test fixtures.

Tests run on CPU for determinism and speed — they verify *correctness* of the
architecture, not training throughput, so the GPU isn't needed here.
"""

import pytest
import torch

from v3gpt.config import ModelConfig


@pytest.fixture(autouse=True)
def _seed() -> None:
    """Seed every test so failures are reproducible."""
    torch.manual_seed(0)


@pytest.fixture
def tiny_config() -> ModelConfig:
    """A deliberately small model: fast to build, exercises every code path
    (including GQA, since n_heads=4 > n_kv_heads=2)."""
    return ModelConfig(
        vocab_size=64,
        max_seq_len=32,
        d_model=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
    )
