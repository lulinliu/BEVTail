from __future__ import annotations

import torch
import torch.nn as nn


class PoseMLP(nn.Module):
    def __init__(self, in_dim: int = 25, hidden_dim: int = 512, out_dim: int = 5120) -> None:
        super().__init__()
        self.input_norm = nn.LayerNorm(in_dim)
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.normal_(self.mlp[-1].weight, std=1e-4)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, pose_25d: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.input_norm(pose_25d))
