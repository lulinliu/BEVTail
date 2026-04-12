from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class BEVBackbone(nn.Module):
    def __init__(self, in_channels: int = 64, out_channels: int = 128) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
        )
        self.blocks = nn.Sequential(
            ResBlock(128),
            ResBlock(128),
            nn.Conv2d(128, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            ResBlock(128),
            ResBlock(128),
        )
        self.out = nn.Conv2d(128, out_channels, 1)

    def forward(self, bev_lss: torch.Tensor) -> torch.Tensor:
        b, t_prime, channels, height, width = bev_lss.shape
        x = bev_lss.reshape(b * t_prime, channels, height, width)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.out(x)
        return x.reshape(b, t_prime, -1, height, width)
