import math

import pytest
import torch

from v3gpt.config import ModelConfig
from v3gpt.model.transformer import Transformer


def test_forward_shapes(tiny_config):
    model = Transformer(tiny_config)
    idx = torch.randint(0, tiny_config.vocab_size, (2, 16))
    logits, loss = model(idx)
    assert logits.shape == (2, 16, tiny_config.vocab_size)
    assert loss is None  # no targets -> no loss


def test_loss_is_finite_scalar(tiny_config):
    model = Transformer(tiny_config)
    idx = torch.randint(0, tiny_config.vocab_size, (2, 16))
    tgt = torch.randint(0, tiny_config.vocab_size, (2, 16))
    _, loss = model(idx, tgt)
    assert loss.ndim == 0 and torch.isfinite(loss)


def test_initial_loss_is_near_uniform(tiny_config):
    # A freshly-initialized model knows nothing, so it should assign roughly equal
    # probability to every token => cross-entropy ≈ ln(vocab_size). This is the
    # classic "is my init sane?" check.
    model = Transformer(tiny_config)
    idx = torch.randint(0, tiny_config.vocab_size, (8, 16))
    tgt = torch.randint(0, tiny_config.vocab_size, (8, 16))
    _, loss = model(idx, tgt)
    assert abs(loss.item() - math.log(tiny_config.vocab_size)) < 0.5


def test_weight_tying_shares_storage(tiny_config):
    model = Transformer(tiny_config)  # tie_embeddings=True by default
    assert model.lm_head.weight is model.tok_emb.weight


def test_untied_embeddings_when_disabled():
    cfg = ModelConfig(
        vocab_size=64, max_seq_len=32, d_model=64, n_layers=2,
        n_heads=4, n_kv_heads=2, tie_embeddings=False,
    )
    model = Transformer(cfg)
    assert model.lm_head.weight is not model.tok_emb.weight


def test_gradients_flow_everywhere(tiny_config):
    model = Transformer(tiny_config)
    idx = torch.randint(0, tiny_config.vocab_size, (2, 16))
    tgt = torch.randint(0, tiny_config.vocab_size, (2, 16))
    _, loss = model(idx, tgt)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None, f"no gradient reached {name}"
        assert torch.isfinite(p.grad).all(), f"non-finite gradient in {name}"


def test_ignore_index_is_respected(tiny_config):
    # Targets marked -100 are excluded from the loss (used to mask the prompt
    # during fine-tuning). Masking some positions must change — but not break —
    # the loss.
    model = Transformer(tiny_config)
    idx = torch.randint(0, tiny_config.vocab_size, (4, 16))
    tgt = torch.randint(0, tiny_config.vocab_size, (4, 16))
    _, full = model(idx, tgt)

    masked = tgt.clone()
    masked[:, :8] = -100
    _, partial = model(idx, masked)

    assert torch.isfinite(partial)
    assert not torch.allclose(full, partial)


def test_rejects_too_long_sequence(tiny_config):
    model = Transformer(tiny_config)
    too_long = torch.randint(0, tiny_config.vocab_size, (1, tiny_config.max_seq_len + 1))
    with pytest.raises(ValueError):
        model(too_long)


def test_generate_extends_sequence(tiny_config):
    model = Transformer(tiny_config)
    prompt = torch.randint(0, tiny_config.vocab_size, (1, 4))
    out = model.generate(prompt, max_new_tokens=5, temperature=0.8, top_k=10)
    assert out.shape == (1, 9)  # 4 prompt + 5 generated
    assert torch.equal(out[:, :4], prompt)  # prompt preserved verbatim
