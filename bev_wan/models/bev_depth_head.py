from __future__ import annotations

import torch
import torch.nn as nn


class BEVDepthHead(nn.Module):
    def __init__(self, in_channels: int = 128, mode: str = "occupancy") -> None:
        super().__init__()
        self.mode = mode
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, bev_features: torch.Tensor) -> torch.Tensor:
        b, t_prime, channels, height, width = bev_features.shape
        x = bev_features.reshape(b * t_prime, channels, height, width)
        out = self.head(x)
        if self.mode == "occupancy":
            out = torch.sigmoid(out)
        return out.reshape(b, t_prime, 1, height, width)
