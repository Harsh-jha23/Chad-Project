"""The single most important sanity test in the whole project.

A correct model + training loop must be able to *memorize* one tiny batch,
driving the loss to nearly zero. If this fails, something is fundamentally
broken (a detached gradient, a wrong mask, a shape bug) — and no amount of real
data or compute will save you. Always get this green before launching a real run.
"""

import torch

from v3gpt.config import ModelConfig
from v3gpt.model.transformer import Transformer


def test_overfits_a_single_batch():
    torch.manual_seed(0)
    cfg = ModelConfig(
        vocab_size=64, max_seq_len=32, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2,
    )
    model = Transformer(cfg)
    model.train()

    # One fixed batch. The task is next-token prediction: given seq[:-1], predict
    # seq[1:]. With enough steps the model should memorize it perfectly.
    seq = torch.randint(0, cfg.vocab_size, (4, 17))
    inputs, targets = seq[:, :-1], seq[:, 1:]

    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    initial_loss = None
    for _ in range(300):
        optimizer.zero_grad()
        _, loss = model(inputs, targets)
        loss.backward()
        optimizer.step()
        if initial_loss is None:
            initial_loss = loss.item()

    final_loss = loss.item()
    assert final_loss < 0.1, (
        f"model failed to overfit: loss only went {initial_loss:.3f} -> {final_loss:.3f}"
    )
