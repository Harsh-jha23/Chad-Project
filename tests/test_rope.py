import torch

from v3gpt.model.rope import apply_rotary_emb, precompute_rope_cache

HEAD_DIM = 16
MAX_SEQ = 64
THETA = 10_000.0


def _rotate_vec_at(vec: torch.Tensor, pos: int, cos, sin) -> torch.Tensor:
    """Rotate a single (head_dim,) vector as if it sat at position `pos`."""
    x = vec.view(1, 1, 1, -1)
    return apply_rotary_emb(x, cos[pos : pos + 1], sin[pos : pos + 1]).view(-1)


def test_preserves_shape():
    cos, sin = precompute_rope_cache(HEAD_DIM, MAX_SEQ, THETA)
    x = torch.randn(2, 32, 3, HEAD_DIM)  # (batch, seq, heads, head_dim)
    assert apply_rotary_emb(x, cos[:32], sin[:32]).shape == x.shape


def test_rotation_preserves_norm():
    # A rotation is orthogonal, so it must not change vector lengths.
    cos, sin = precompute_rope_cache(HEAD_DIM, MAX_SEQ, THETA)
    x = torch.randn(2, 32, 3, HEAD_DIM)
    out = apply_rotary_emb(x, cos[:32], sin[:32])
    assert torch.allclose(x.norm(dim=-1), out.norm(dim=-1), atol=1e-5)


def test_position_zero_is_identity():
    # At position 0 the angle is 0 (cos=1, sin=0), so nothing should move.
    cos, sin = precompute_rope_cache(HEAD_DIM, MAX_SEQ, THETA)
    x = torch.randn(1, MAX_SEQ, 1, HEAD_DIM)
    out = apply_rotary_emb(x, cos, sin)
    assert torch.allclose(out[:, 0], x[:, 0], atol=1e-6)


def test_attention_score_depends_only_on_relative_position():
    # THE defining property of RoPE: <rotate(q, m), rotate(k, n)> depends only on
    # (m - n). Two pairs with the same gap must give the same score.
    cos, sin = precompute_rope_cache(HEAD_DIM, MAX_SEQ, THETA)
    q = torch.randn(HEAD_DIM)
    k = torch.randn(HEAD_DIM)

    score_gap2_a = torch.dot(_rotate_vec_at(q, 5, cos, sin), _rotate_vec_at(k, 3, cos, sin))
    score_gap2_b = torch.dot(_rotate_vec_at(q, 9, cos, sin), _rotate_vec_at(k, 7, cos, sin))
    assert torch.allclose(score_gap2_a, score_gap2_b, atol=1e-4)
