from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def _causal_temporal_subsample(cam_depths: torch.Tensor, target_length: int) -> torch.Tensor:
    source_length = cam_depths.shape[2]
    indices = [min(i * 4, source_length - 1) for i in range(target_length)]
    return cam_depths[:, :, indices]


class LSSEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 64,
        bev_range: float = 50.0,
        bev_resolution: float = 0.5,
    ) -> None:
        super().__init__()
        self.bev_range = bev_range
        self.bev_resolution = bev_resolution
        self.bev_size = int(2 * bev_range / bev_resolution)
        self.feature_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(
        self,
        cam_features: torch.Tensor,
        cam_depths: torch.Tensor,
        cam_intrinsics: torch.Tensor,
        cam_extrinsics: torch.Tensor,
    ) -> torch.Tensor:
        b, n, t_prime, c, h_feat, w_feat = cam_features.shape
        _, _, t_raw, _, h_img, w_img = cam_depths.shape

        feat_flat = rearrange(cam_features, "b n t c h w -> (b n t) c h w")
        feat_flat = self.feature_proj(feat_flat)
        feat_proj = rearrange(feat_flat, "(b n t) c h w -> b n t c h w", b=b, n=n, t=t_prime)

        if t_raw != t_prime:
            depth = _causal_temporal_subsample(cam_depths, t_prime)
        else:
            depth = cam_depths
        depth = rearrange(depth, "b n t c h w -> (b n t) c h w")
        depth = F.adaptive_avg_pool2d(depth, (h_feat, w_feat))
        depth = rearrange(depth, "(b n t) c h w -> b n t c h w", b=b, n=n, t=t_prime)

        bev_accum = torch.zeros(
            b,
            t_prime,
            feat_proj.shape[3],
            self.bev_size,
            self.bev_size,
            device=cam_features.device,
            dtype=feat_proj.dtype,
        )
        bev_count = torch.zeros(
            b,
            t_prime,
            1,
            self.bev_size,
            self.bev_size,
            device=cam_features.device,
            dtype=cam_features.dtype,
        )

        u = torch.arange(w_feat, device=cam_features.device, dtype=torch.float32)
        v = torch.arange(h_feat, device=cam_features.device, dtype=torch.float32)
        vv, uu = torch.meshgrid(v, u, indexing="ij")
        full_u = uu * (w_img / max(w_feat, 1))
        full_v = vv * (h_img / max(h_feat, 1))

        for cam_idx in range(n):
            features = feat_proj[:, cam_idx]
            cam_depth = depth[:, cam_idx]
            intrinsics = cam_intrinsics[:, cam_idx]
            extrinsics = cam_extrinsics[:, cam_idx]
            self._splat_single_camera(
                features=features,
                depth=cam_depth,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                full_u=full_u,
                full_v=full_v,
                bev_accum=bev_accum,
                bev_count=bev_count,
            )

        return bev_accum / bev_count.clamp_min(1.0).to(dtype=bev_accum.dtype)

    def _splat_single_camera(
        self,
        *,
        features: torch.Tensor,
        depth: torch.Tensor,
        intrinsics: torch.Tensor,
        extrinsics: torch.Tensor,
        full_u: torch.Tensor,
        full_v: torch.Tensor,
        bev_accum: torch.Tensor,
        bev_count: torch.Tensor,
    ) -> None:
        b, t_prime, channels, h_feat, w_feat = features.shape

        for batch_idx in range(b):
            fx = intrinsics[batch_idx, 0, 0]
            fy = intrinsics[batch_idx, 1, 1]
            cx = intrinsics[batch_idx, 0, 2]
            cy = intrinsics[batch_idx, 1, 2]
            fx = fx if torch.abs(fx) > 1e-6 else torch.tensor(1.0, device=fx.device, dtype=fx.dtype)
            fy = fy if torch.abs(fy) > 1e-6 else torch.tensor(1.0, device=fy.device, dtype=fy.dtype)

            x_cam = (full_u - cx) / fx
            y_cam = (full_v - cy) / fy

            for frame_idx in range(t_prime):
                d = depth[batch_idx, frame_idx, 0]
                valid = d > 0
                if not valid.any():
                    continue

                x = (x_cam * d).reshape(-1)
                y = (y_cam * d).reshape(-1)
                z = d.reshape(-1)
                ones = torch.ones_like(z)
                pts_cam = torch.stack([x, y, z, ones], dim=-1)
                pts_ego = (extrinsics[batch_idx] @ pts_cam.T).T

                bev_x = torch.floor((pts_ego[:, 0] + self.bev_range) / self.bev_resolution).long()
                bev_y = torch.floor((pts_ego[:, 1] + self.bev_range) / self.bev_resolution).long()
                mask = valid.reshape(-1)
                mask = mask & (bev_x >= 0) & (bev_x < self.bev_size) & (bev_y >= 0) & (bev_y < self.bev_size)
                if not mask.any():
                    continue

                feat_flat = features[batch_idx, frame_idx].permute(1, 2, 0).reshape(-1, channels)
                valid_idx = mask.nonzero(as_tuple=True)[0]
                bev_accum[batch_idx, frame_idx, :, bev_y[valid_idx], bev_x[valid_idx]] += feat_flat[valid_idx].T
                bev_count[batch_idx, frame_idx, 0, bev_y[valid_idx], bev_x[valid_idx]] += 1
