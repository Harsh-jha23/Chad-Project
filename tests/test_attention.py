import dataclasses

import torch

from v3gpt.model.attention import GroupedQueryAttention, repeat_kv
from v3gpt.model.rope import precompute_rope_cache


def _rope(cfg, seq):
    cos, sin = precompute_rope_cache(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
    return cos[:seq], sin[:seq]


def test_output_shape(tiny_config):
    attn = GroupedQueryAttention(tiny_config)
    cos, sin = _rope(tiny_config, 16)
    x = torch.randn(2, 16, tiny_config.d_model)
    assert attn(x, cos, sin).shape == x.shape


def test_repeat_kv_expands_correctly():
    # 2 kv heads, repeated 3x -> 6 heads, and the copies must be identical.
    x = torch.randn(1, 2, 5, 8)  # (batch, n_kv_heads, seq, head_dim)
    out = repeat_kv(x, n_rep=3)
    assert out.shape == (1, 6, 5, 8)
    # heads 0,1,2 are all copies of original head 0
    assert torch.allclose(out[:, 0], out[:, 1]) and torch.allclose(out[:, 0], out[:, 2])
    assert torch.allclose(out[:, 0], x[:, 0])


def test_is_causal(tiny_config):
    # Changing the last token must not alter the outputs at earlier positions —
    # otherwise information is leaking backwards from the future.
    attn = GroupedQueryAttention(tiny_config).eval()
    cos, sin = _rope(tiny_config, 12)
    x = torch.randn(1, 12, tiny_config.d_model)

    out1 = attn(x, cos, sin)
    x2 = x.clone()
    x2[:, -1, :] = torch.randn(tiny_config.d_model)
    out2 = attn(x2, cos, sin)

    assert torch.allclose(out1[:, :-1], out2[:, :-1], atol=1e-5)  # past unchanged
    assert not torch.allclose(out1[:, -1], out2[:, -1], atol=1e-5)  # last did change


def test_sdpa_matches_manual(tiny_config):
    # The fused SDPA path and the hand-written math must agree numerically.
    cos, sin = _rope(tiny_config, 10)
    x = torch.randn(2, 10, tiny_config.d_model)

    sdpa = GroupedQueryAttention(tiny_config).eval()
    manual = GroupedQueryAttention(dataclasses.replace(tiny_config, use_sdpa=False)).eval()
    manual.load_state_dict(sdpa.state_dict())  # identical weights

    assert torch.allclose(sdpa(x, cos, sin), manual(x, cos, sin), atol=1e-5)
