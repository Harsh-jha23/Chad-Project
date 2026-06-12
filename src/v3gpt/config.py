"""Model hyper-parameters.

Everything that defines the *shape* of the network lives here in one place, so a
checkpoint can be fully reconstructed from a single `ModelConfig`. Training-loop
settings (learning rate, batch size, ...) deliberately live elsewhere — this is
strictly the architecture.
"""

from dataclasses import dataclass


@dataclass
class ModelConfig:
    # --- vocabulary & sequence -------------------------------------------------
    vocab_size: int = 8192        # set to match the trained tokenizer
    max_seq_len: int = 512        # longest context the model can attend over

    # --- transformer dimensions ------------------------------------------------
    d_model: int = 384            # residual-stream / embedding width
    n_layers: int = 6             # number of transformer blocks
    n_heads: int = 6              # number of *query* heads
    n_kv_heads: int = 2           # number of *key/value* heads (GQA: n_kv_heads < n_heads)
    d_ff: int | None = None       # SwiGLU hidden width; if None, derived below

    # --- numerics & regularization --------------------------------------------
    rope_theta: float = 10_000.0  # RoPE base frequency
    norm_eps: float = 1e-5        # RMSNorm epsilon (avoids divide-by-zero)
    dropout: float = 0.0          # residual dropout; bump up for tiny datasets

    # --- toggles ---------------------------------------------------------------
    tie_embeddings: bool = True   # share input embedding & output projection weights
    use_sdpa: bool = True         # True: fused F.scaled_dot_product_attention (fast)
                                  # False: explicit hand-written attention (readable)

    def __post_init__(self) -> None:
        # Each query head gets d_model/n_heads channels; this must divide evenly.
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})"
            )
        # GQA: query heads are split into n_kv_heads groups, so this must divide too.
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                f"n_heads ({self.n_heads}) must be divisible by n_kv_heads ({self.n_kv_heads})"
            )
        # RoPE rotates dimensions in pairs, so head_dim has to be even.
        if self.head_dim % 2 != 0:
            raise ValueError(f"head_dim ({self.head_dim}) must be even for RoPE")

        if self.d_ff is None:
            self.d_ff = self._default_ffn_width()

    @property
    def head_dim(self) -> int:
        """Channels per attention head."""
        return self.d_model // self.n_heads

    @property
    def n_rep(self) -> int:
        """How many query heads share each key/value head (GQA repeat factor)."""
        return self.n_heads // self.n_kv_heads

    def _default_ffn_width(self) -> int:
        """Llama's SwiGLU sizing rule.

        A vanilla FFN uses hidden = 4 * d_model. SwiGLU has three weight matrices
        instead of two, so to keep the parameter count comparable Llama scales the
        hidden width by 2/3, then rounds up to a hardware-friendly multiple.
        """
        hidden = int(2 / 3 * 4 * self.d_model)
        multiple = 64
        return multiple * ((hidden + multiple - 1) // multiple)
