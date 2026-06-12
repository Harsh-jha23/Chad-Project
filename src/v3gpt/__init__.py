"""v3gpt — a small decoder-only transformer built from scratch for learning.

Architecture (modern Llama-style):
    - Byte-level BPE tokenizer
    - Rotary positional embeddings (RoPE)
    - Grouped-query attention (GQA)
    - SwiGLU feed-forward
    - RMSNorm (pre-norm)
"""

from v3gpt.config import ModelConfig
from v3gpt.model.transformer import Transformer

__all__ = ["ModelConfig", "Transformer"]
