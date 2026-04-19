from __future__ import annotations

import torch
import torch.nn as nn


class CamIDEmbed(nn.Module):
    def __init__(self, num_views: int = 6, dim: int = 5120) -> None:
        super().__init__()
        self.embedding = nn.Embedding(num_views, dim)
        nn.init.normal_(self.embedding.weight, mean=0.0, std=0.02)

    def forward(self, view_ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(view_ids)


class PluckerMLP(nn.Module):
    """Maps 6D Plucker coordinates to the Wan hidden dimension."""

    def __init__(self, in_dim: int = 6, out_dim: int = 5120, hidden: int = 256) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden, out_dim)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, plucker: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(plucker)))
