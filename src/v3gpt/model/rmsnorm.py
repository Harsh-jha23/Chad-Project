"""RMSNorm — Root Mean Square layer normalization.

LayerNorm centers (subtracts the mean) *and* scales (divides by std). RMSNorm
drops the centering and only rescales each vector by its root-mean-square:

    rms(x) = sqrt( mean(x_i^2) + eps )
    y      = x / rms(x) * weight

Why it wins for transformers: it's cheaper (no mean, no bias) and works just as
well in practice. It's the norm used by Llama, Mistral, Gemma, etc.
"""

import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        # One learnable gain per channel; starts at 1 so the layer is initially
        # an identity-preserving rescale.
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        # Normalize over the last (feature) dimension. rsqrt = 1/sqrt, fused.
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # The normalization statistic is computed in float32 for numerical
        # stability (important once we train in bf16), then cast back to the
        # input dtype before applying the learnable gain.
        normed = self._norm(x.float()).type_as(x)
        return normed * self.weight
