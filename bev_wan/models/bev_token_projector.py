from __future__ import annotations

import torch
import torch.nn as nn


class BEVTokenProjector(nn.Module):
    def __init__(self, in_dim: int = 128, out_dim: int = 5120) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        nn.init.normal_(self.proj.weight, std=(1.0 / (in_dim**0.5)))
        nn.init.zeros_(self.proj.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.proj(self.norm(tokens))
