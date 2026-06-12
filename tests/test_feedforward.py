import torch

from v3gpt.model.feedforward import SwiGLU


def test_preserves_shape():
    ff = SwiGLU(d_model=64, d_ff=128)
    x = torch.randn(2, 10, 64)
    assert ff(x).shape == x.shape


def test_uses_three_projections():
    # SwiGLU's distinguishing feature vs a plain FFN: a gate, an up, and a down.
    ff = SwiGLU(d_model=64, d_ff=128)
    assert {"w_gate", "w_up", "w_down"} <= dict(ff.named_children()).keys()
