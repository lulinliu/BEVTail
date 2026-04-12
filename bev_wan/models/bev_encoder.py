from __future__ import annotations

import torch
import torch.nn as nn

from .bev_backbone import BEVBackbone
from .lss_encoder import LSSEncoder


class BEVEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 16,
        lss_channels: int = 64,
        backbone_channels: int = 128,
        bev_range: float = 50.0,
        bev_resolution: float = 0.5,
    ) -> None:
        super().__init__()
        self.lss = LSSEncoder(
            in_channels=in_channels,
            out_channels=lss_channels,
            bev_range=bev_range,
            bev_resolution=bev_resolution,
        )
        self.backbone = BEVBackbone(in_channels=lss_channels, out_channels=backbone_channels)

    def forward(
        self,
        cam_features: torch.Tensor,
        cam_depths: torch.Tensor,
        cam_intrinsics: torch.Tensor,
        cam_extrinsics: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lss_out = self.lss(cam_features, cam_depths, cam_intrinsics, cam_extrinsics)
        bev = self.backbone(lss_out)
        bev_depth_monitor = lss_out.mean(dim=2, keepdim=True)
        return bev, bev_depth_monitor
