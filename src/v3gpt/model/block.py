"""A single transformer block (pre-norm residual).

Two sub-layers, each wrapped in a residual connection:

    x = x + attention(norm(x))
    x = x + feedforward(norm(x))

This is the *pre-norm* arrangement (normalize the input to each sub-layer, then
add the result back to the untouched residual stream). Pre-norm keeps a clean
gradient highway straight through every block, which is why deep transformers
train stably with it — the post-norm original needed careful warmup to match.
"""

import torch
import torch.nn as nn

from v3gpt.config import ModelConfig
from v3gpt.model.attention import GroupedQueryAttention
from v3gpt.model.feedforward import SwiGLU
from v3gpt.model.rmsnorm import RMSNorm


class TransformerBlock(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.attn = GroupedQueryAttention(config)
        self.ffn_norm = RMSNorm(config.d_model, config.norm_eps)
        self.ffn = SwiGLU(config.d_model, config.d_ff)
        # Dropout on each sub-layer's output before it rejoins the residual
        # stream. Off by default; useful when the dataset is small.
        self.dropout = nn.Dropout(config.dropout)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        x = x + self.dropout(self.attn(self.attn_norm(x), cos, sin))
        x = x + self.dropout(self.ffn(self.ffn_norm(x)))
        return x
