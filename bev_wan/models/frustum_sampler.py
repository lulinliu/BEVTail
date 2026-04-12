from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrustumSampler(nn.Module):
    def __init__(
        self,
        bev_channels: int = 128,
        grid_h: int = 30,
        grid_w: int = 45,
        depth_bins: list[float] | tuple[float, ...] = (5.0, 15.0, 30.0, 50.0),
        bev_range: float = 50.0,
        bev_resolution: float = 0.5,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.register_buffer("depth_bins", torch.tensor(depth_bins, dtype=torch.float32))
        self.bev_range = bev_range
        self.bev_resolution = bev_resolution
        self.bev_size = int(2 * bev_range / bev_resolution)
        self.depth_attention = nn.Sequential(
            nn.Linear(bev_channels, 64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        bev_features: torch.Tensor,
        cam_intrinsics: torch.Tensor,
        cam_extrinsics: torch.Tensor,
        image_size: tuple[int, int],
    ) -> torch.Tensor:
        b, t_prime, channels, h_bev, w_bev = bev_features.shape
        height, width = image_size
        device = bev_features.device

        u = torch.linspace(0, width - 1, self.grid_w, device=device)
        v = torch.linspace(0, height - 1, self.grid_h, device=device)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        pixel_grid = torch.stack(
            [uu.flatten(), vv.flatten(), torch.ones_like(uu.flatten())],
            dim=-1,
        )
        pixel_grid = pixel_grid.unsqueeze(0).expand(b, -1, -1)

        intrinsics_inv = torch.inverse(cam_intrinsics.float())
        sampled_per_depth = []
        for depth_value in self.depth_bins.float():
            rays = torch.einsum("bij,bnj->bni", intrinsics_inv, pixel_grid.float()) * depth_value
            points_h = torch.cat([rays, torch.ones_like(rays[..., :1])], dim=-1)
            points_ego = torch.einsum("bij,bnj->bni", cam_extrinsics.float(), points_h)[..., :3]

            bev_x = (points_ego[..., 0] + self.bev_range) / self.bev_resolution
            bev_y = (points_ego[..., 1] + self.bev_range) / self.bev_resolution
            bev_x_norm = 2 * bev_x / max(self.bev_size - 1, 1) - 1
            bev_y_norm = 2 * bev_y / max(self.bev_size - 1, 1) - 1
            sample_grid = torch.stack([bev_x_norm, bev_y_norm], dim=-1).unsqueeze(1)

            bev_flat = bev_features.reshape(b * t_prime, channels, h_bev, w_bev)
            sample_grid_flat = sample_grid.unsqueeze(1).expand(-1, t_prime, -1, -1, -1).reshape(
                b * t_prime, 1, -1, 2
            )
            sampled = F.grid_sample(
                bev_flat.float(),
                sample_grid_flat.float(),
                mode="bilinear",
                align_corners=True,
                padding_mode="zeros",
            )
            sampled = sampled.squeeze(2).permute(0, 2, 1).reshape(b, t_prime, -1, channels)
            sampled_per_depth.append(sampled.to(dtype=bev_features.dtype))

        tokens_depth = torch.stack(sampled_per_depth, dim=-2)
        scores = self.depth_attention(tokens_depth).squeeze(-1)
        weights = F.softmax(scores, dim=-1)
        tokens = (tokens_depth * weights.unsqueeze(-1)).sum(dim=-2)
        return tokens
