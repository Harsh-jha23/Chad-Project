import torch

from v3gpt.model.rmsnorm import RMSNorm


def test_preserves_shape():
    norm = RMSNorm(dim=16)
    x = torch.randn(2, 8, 16)
    assert norm(x).shape == x.shape


def test_output_has_unit_rms():
    # With the default weight (all ones), each normalized vector should have a
    # root-mean-square of ~1 — that's the whole point of the layer.
    norm = RMSNorm(dim=128)
    x = torch.randn(4, 128) * 5.0  # arbitrary scale
    out = norm(x)
    rms = out.pow(2).mean(dim=-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_matches_manual_reference():
    dim, eps = 10, 1e-5
    norm = RMSNorm(dim=dim, eps=eps)
    norm.weight.data.uniform_(0.5, 1.5)  # non-trivial gain

    x = torch.randn(3, dim)
    expected = x / (x.pow(2).mean(-1, keepdim=True) + eps).sqrt() * norm.weight
    assert torch.allclose(norm(x), expected, atol=1e-5)
