"""Grouped-Query Attention (GQA) with rotary embeddings.

Standard multi-head attention gives every query head its own key/value head.
GQA instead lets several query heads *share* one key/value head. With n_heads=6
and n_kv_heads=2, the 6 query heads form 2 groups of 3, and each group reads
from a single K/V head.

Why: at inference time the K/V tensors are cached for every past token, and that
cache dominates memory. Fewer K/V heads => a smaller cache => faster, cheaper
generation, with almost no quality loss. (On a tiny model the savings are
small — we implement it to learn the mechanism that every modern LLM uses.)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from v3gpt.config import ModelConfig
from v3gpt.model.rope import apply_rotary_emb


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Expand each key/value head into `n_rep` copies so it can pair with every
    query head in its group.

    x : (batch, n_kv_heads, seq, head_dim) -> (batch, n_kv_heads * n_rep, seq, head_dim)

    We use expand (a view, no data copied) then reshape. This is the simple,
    readable way to do GQA; production kernels avoid the materialization entirely.
    """
    if n_rep == 1:
        return x
    batch, n_kv_heads, seq, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(batch, n_kv_heads, n_rep, seq, head_dim)
        .reshape(batch, n_kv_heads * n_rep, seq, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.n_rep = config.n_rep
        self.use_sdpa = config.use_sdpa
        self.dropout_p = config.dropout

        # Projections have no bias (the norm before them already handles shifts).
        # Note the asymmetric output sizes: queries use all heads, but keys and
        # values only use the (fewer) K/V heads — that's the GQA parameter saving.
        self.wq = nn.Linear(config.d_model, self.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(config.d_model, self.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(self.n_heads * self.head_dim, config.d_model, bias=False)

    def forward(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        batch, seq, _ = x.shape

        # Project into queries, keys, values and split into heads.
        # Shapes: q -> (B, T, n_heads, head_dim), k/v -> (B, T, n_kv_heads, head_dim)
        q = self.wq(x).view(batch, seq, self.n_heads, self.head_dim)
        k = self.wk(x).view(batch, seq, self.n_kv_heads, self.head_dim)
        v = self.wv(x).view(batch, seq, self.n_kv_heads, self.head_dim)

        # Inject position by rotating queries and keys (values are left alone).
        q = apply_rotary_emb(q, cos, sin)
        k = apply_rotary_emb(k, cos, sin)

        # Move the head axis next to batch: (B, n_heads, T, head_dim). Attention
        # is a batched matmul over the (T, head_dim) matrices, one per head.
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # GQA: replicate each K/V head across the query heads that share it, so
        # the heads line up for the matmul.
        k = repeat_kv(k, self.n_rep)
        v = repeat_kv(v, self.n_rep)

        if self.use_sdpa:
            # Fused kernel: scaling, causal masking, softmax and the V matmul all
            # happen inside one optimized op (FlashAttention-style where available).
            out = F.scaled_dot_product_attention(
                q, k, v,
                is_causal=True,
                dropout_p=self.dropout_p if self.training else 0.0,
            )
        else:
            out = self._manual_attention(q, k, v, seq)

        # Recombine heads: (B, n_heads, T, head_dim) -> (B, T, d_model).
        out = out.transpose(1, 2).contiguous().view(batch, seq, -1)
        return self.wo(out)

    def _manual_attention(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seq: int
    ) -> torch.Tensor:
        """The same computation as SDPA, written out so the math is visible.

        attention(Q, K, V) = softmax( Q Kᵀ / sqrt(head_dim) + causal_mask ) V
        """
        # Similarity of every query to every key. Scale by sqrt(head_dim) to keep
        # the logits from growing with dimension (which would saturate softmax).
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Causal mask: a token may attend to itself and the past, never the
        # future. We add -inf to the upper triangle so softmax zeroes it out.
        causal = torch.triu(
            torch.full((seq, seq), float("-inf"), device=q.device), diagonal=1
        )
        scores = scores + causal

        weights = F.softmax(scores, dim=-1)
        if self.training and self.dropout_p > 0:
            weights = F.dropout(weights, p=self.dropout_p)
        return weights @ v
