"""SwiGLU feed-forward network.

A classic transformer FFN is: down( relu( up(x) ) ) — two matrices, one
nonlinearity. SwiGLU replaces it with a *gated* unit that uses three matrices:

    SwiGLU(x) = down( silu(gate(x)) * up(x) )

`gate(x)` passed through SiLU acts as a soft, learned gate that modulates `up(x)`
element-wise. SiLU (a.k.a. swish) is x * sigmoid(x): smooth, non-monotonic, and
empirically a better FFN activation than ReLU/GELU. This gated variant is what
Llama/Mistral/PaLM use; it consistently beats the plain FFN at equal parameters.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        # Two parallel projections up into the hidden width...
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)  # becomes the gate
        self.w_up = nn.Linear(d_model, d_ff, bias=False)    # the value being gated
        # ...and one projection back down to the model width.
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
