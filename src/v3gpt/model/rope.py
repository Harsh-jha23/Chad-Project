"""RoPE — Rotary Positional Embeddings.

Instead of *adding* a position vector to the token embedding (the original
"absolute" scheme), RoPE *rotates* the query and key vectors by an angle that
depends on the position. Each consecutive pair of channels is treated as a 2-D
point and rotated; channel-pairs further along the head use slower frequencies.

The magic property: the dot product between a rotated query at position m and a
rotated key at position n depends only on their *relative* distance (m - n).
So attention naturally becomes relative-position aware, and the model can
generalize to distances it saw during training.

Convention used here is the "rotate-half" form (GPT-NeoX / HF Llama):
    q_rot = q * cos + rotate_half(q) * sin
where rotate_half pairs channel i with channel i + head_dim/2.
"""

import torch


def precompute_rope_cache(
    head_dim: int, max_seq_len: int, theta: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precompute the cos/sin rotation tables once, up front.

    Returns two tensors of shape (max_seq_len, head_dim). We compute them a
    single time and cache them as model buffers — they never change during
    training, so recomputing per step would be pure waste.
    """
    # Frequencies for each channel-pair: theta^(-2i/head_dim) for i in 0..head_dim/2.
    # Low i -> high frequency (fast rotation); high i -> low frequency (slow).
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))

    # Outer product of positions x frequencies -> angle for every (pos, pair).
    positions = torch.arange(max_seq_len).float()
    angles = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim/2)

    # Duplicate the angles so the table lines up with the rotate-half layout,
    # where the first and second halves of the head share the same frequencies.
    angles = torch.cat((angles, angles), dim=-1)  # (max_seq_len, head_dim)
    return angles.cos(), angles.sin()


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Map [x1, x2] -> [-x2, x1], pairing channel i with channel i + head_dim/2.

    This is the 90° rotation that, combined with cos/sin scaling, produces the
    rotation of each 2-D channel-pair.
    """
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Rotate the per-head vectors in `x` by the cached angles.

    x        : (batch, seq, n_heads, head_dim)
    cos, sin : (seq, head_dim)  — already sliced to the current sequence length
    """
    # Insert batch and head axes so the tables broadcast across them.
    cos = cos[None, :, None, :].to(x.dtype)
    sin = sin[None, :, None, :].to(x.dtype)
    return (x * cos) + (rotate_half(x) * sin)
