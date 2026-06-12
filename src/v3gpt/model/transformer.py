"""The full decoder-only transformer.

Pipeline:
    token ids -> embedding -> N transformer blocks -> final RMSNorm -> logits

RoPE rotation tables are precomputed once and shared by every block. The output
projection optionally ties its weights to the input embedding (a common trick
that saves parameters and tends to help small models).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from v3gpt.config import ModelConfig
from v3gpt.model.block import TransformerBlock
from v3gpt.model.rmsnorm import RMSNorm
from v3gpt.model.rope import precompute_rope_cache


class Transformer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config

        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList(
            TransformerBlock(config) for _ in range(config.n_layers)
        )
        self.norm = RMSNorm(config.d_model, config.norm_eps)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)

        # Weight tying: the matrix that maps tokens->vectors (embedding) and the
        # one that maps vectors->token-logits (lm_head) are forced to be the same
        # transposed matrix. Saves vocab_size * d_model parameters and couples the
        # two representations, which helps when data is scarce.
        if config.tie_embeddings:
            self.lm_head.weight = self.tok_emb.weight

        # RoPE tables for the maximum sequence length. Registered as non-persistent
        # buffers: they move with .to(device) but aren't saved in checkpoints
        # (they're cheap to recompute and fully determined by the config).
        cos, sin = precompute_rope_cache(
            config.head_dim, config.max_seq_len, config.rope_theta
        )
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self._scale_residual_projections()

    # -- initialization --------------------------------------------------------

    def _init_weights(self, module: nn.Module) -> None:
        """GPT-2 style init: small normal weights, zero biases."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self) -> None:
        """Shrink the projections that write into the residual stream.

        Every block adds two contributions (attention out + FFN out) to the
        residual stream, so after N layers the variance has grown ~2N-fold. GPT-2
        counteracts this by scaling those output projections by 1/sqrt(2N) at
        init, keeping activations well-behaved in deep models.
        """
        scale = 0.02 / math.sqrt(2 * self.config.n_layers)
        for name, param in self.named_parameters():
            if name.endswith("wo.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(param, mean=0.0, std=scale)

    def num_params(self, non_embedding: bool = True) -> int:
        """Count parameters. With tied weights the embedding *is* the lm_head, so
        we report the non-embedding count by default — the usual way model size is
        quoted for comparison."""
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    # -- forward ---------------------------------------------------------------

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """idx: (batch, seq) token ids. targets: optional (batch, seq) next tokens.

        Returns (logits, loss). Loss is None at inference. Target positions set to
        -100 are ignored (used later to mask the prompt during fine-tuning).
        """
        _, seq = idx.shape
        if seq > self.config.max_seq_len:
            raise ValueError(
                f"sequence length {seq} exceeds max_seq_len {self.config.max_seq_len}"
            )

        x = self.tok_emb(idx)

        # Slice the RoPE tables to the current sequence length.
        cos = self.rope_cos[:seq]
        sin = self.rope_sin[:seq]

        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # reshape (not view): targets is often a non-contiguous slice such as
            # `seq[:, 1:]`, which .view() cannot flatten.
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
            )
        return logits, loss

    # -- generation ------------------------------------------------------------

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively extend `idx` by sampling one token at a time.

        This is the simple, correct-but-slow version: it re-runs the whole context
        every step (no KV cache). The cached, fast version comes in the inference
        phase — this one is for sanity-checking and small samples during training.
        """
        self.eval()
        for _ in range(max_new_tokens):
            # Never feed more than the model's context window.
            idx_cond = idx[:, -self.config.max_seq_len :]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :]  # only the last position predicts the next token

            if temperature == 0.0:
                # Greedy: always take the most likely token.
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    # Keep only the top-k logits; set the rest to -inf so they
                    # get zero probability after softmax.
                    kth = logits.topk(top_k, dim=-1).values[:, -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

            idx = torch.cat((idx, next_token), dim=1)
        return idx
