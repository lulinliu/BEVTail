# Module Spec: BEV Encoder (LSS + Backbone)

**Files**:
- `bev_wan/models/lss_encoder.py`
- `bev_wan/models/bev_backbone.py`
- `bev_wan/models/bev_encoder.py` (composition)

## Purpose

Lift 2D camera features to 3D using known LiDAR depth, splat to a BEV grid, then refine with a CNN backbone to produce a "world state" representation.

## Input / Output Contract

### LSSEncoder

```python
def forward(
    cam_features: Tensor,   # (B, 6, T', 16, H/8, W/8)       bf16 or fp32
    cam_depths: Tensor,     # (B, 6, T, 1, H, W) at full res, meters
    cam_intrinsics: Tensor, # (B, 6, 3, 3), scaled to (H, W)
    cam_extrinsics: Tensor, # (B, 6, 4, 4), sensor-to-vehicle
) -> Tensor:                # (B, T', 64, 200, 200)
```

### BEVBackbone

```python
def forward(
    lss_out: Tensor,        # (B, T', 64, 200, 200)
) -> Tensor:                # (B, T', 128, 200, 200)
```

### BEVEncoder (composition)

```python
def forward(
    cam_features, cam_depths, cam_intrinsics, cam_extrinsics,
) -> tuple[Tensor, Tensor]:
    # bev_features: (B, T', 128, 200, 200)
    # bev_depth:    (B, T', 1, 200, 200)   # LSS splat mass for monitoring only
```

## LSSEncoder Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class LSSEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 16,          # Wan-VAE latent channels
        out_channels: int = 64,
        bev_range: float = 50.0,
        bev_resolution: float = 0.5,
    ):
        super().__init__()
        self.bev_range = bev_range
        self.bev_resolution = bev_resolution
        self.bev_size = int(2 * bev_range / bev_resolution)  # 200

        # Learnable projection before splatting
        self.feature_proj = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, cam_features, cam_depths, cam_intrinsics, cam_extrinsics):
        B, N, Tprime, C, H_feat, W_feat = cam_features.shape
        T = cam_depths.shape[2]
        H, W = cam_depths.shape[-2:]
        device = cam_features.device

        # 1. Project cam features to BEV-compatible channels
        feat_flat = rearrange(cam_features, "b n t c h w -> (b n t) c h w")
        feat_flat = self.feature_proj(feat_flat)  # (B*N*T', out_c, H_feat, W_feat)

        # 2. Downsample depth temporally (T -> T') and spatially (H,W -> H_feat,W_feat)
        # Temporal: take every 4th frame (causal, keeps first)
        # This matches Wan-VAE's temporal compression T' = ceil(T/4) + 1
        if T != Tprime:
            depth = _causal_temporal_subsample(cam_depths, Tprime)  # (B, N, T', 1, H, W)
        else:
            depth = cam_depths
        depth = rearrange(depth, "b n t c h w -> (b n t) c h w")
        depth = F.adaptive_avg_pool2d(depth, (H_feat, W_feat))
        # (B*N*T', 1, H_feat, W_feat)

        # 3. Build 3D points for each (feature pixel, depth)
        # Pixel grid at feature resolution
        u_grid = torch.arange(W_feat, device=device, dtype=torch.float32)
        v_grid = torch.arange(H_feat, device=device, dtype=torch.float32)
        grid_v, grid_u = torch.meshgrid(v_grid, u_grid, indexing="ij")
        # Pixels at feature resolution map to (u * downsample, v * downsample) in original image
        downsample = H // H_feat  # should be 8
        u_full = grid_u * downsample  # (H_feat, W_feat)
        v_full = grid_v * downsample

        # Intrinsics apply to full-resolution pixels
        fx = cam_intrinsics[..., 0, 0]  # (B, N)
        fy = cam_intrinsics[..., 1, 1]
        cx = cam_intrinsics[..., 0, 2]
        cy = cam_intrinsics[..., 1, 2]

        # Backproject: P_cam = [(u-cx)/fx, (v-cy)/fy, 1] * depth
        # Need to broadcast intrinsics over (H_feat, W_feat) and flatten
        # For efficiency, do it per (b, n):
        bev_accum = torch.zeros(B, Tprime, feat_flat.shape[1], self.bev_size, self.bev_size,
                                device=device, dtype=feat_flat.dtype)
        bev_count = torch.zeros(B, Tprime, 1, self.bev_size, self.bev_size,
                                device=device)

        # Reshape for per-camera processing
        feat_bntchw = rearrange(feat_flat, "(b n t) c h w -> b n t c h w", b=B, n=N, t=Tprime)
        depth_bnt1hw = rearrange(depth, "(b n t) c h w -> b n t c h w", b=B, n=N, t=Tprime)

        for n in range(N):
            K = cam_intrinsics[:, n]       # (B, 3, 3)
            E = cam_extrinsics[:, n]       # (B, 4, 4)
            f_ntchw = feat_bntchw[:, n]    # (B, T', out_c, H_feat, W_feat)
            d_nt1hw = depth_bnt1hw[:, n]   # (B, T', 1, H_feat, W_feat)

            self._splat_single_camera(
                features=f_ntchw,
                depth=d_nt1hw,
                intrinsics=K,
                extrinsics=E,
                downsample=downsample,
                bev_accum=bev_accum,
                bev_count=bev_count,
            )

        # Average pooling: divide accum by count
        bev = bev_accum / bev_count.clamp(min=1.0)
        return bev  # (B, T', 64, 200, 200)

    def _splat_single_camera(self, features, depth, intrinsics, extrinsics,
                              downsample, bev_accum, bev_count):
        """
        Splat one camera's features to the BEV grid.
        Mutates bev_accum and bev_count in place.
        """
        B, Tprime, C, Hf, Wf = features.shape

        # Build feature-resolution pixel grid
        device = features.device
        u = torch.arange(Wf, device=device).float() * downsample  # full-res u
        v = torch.arange(Hf, device=device).float() * downsample
        vv, uu = torch.meshgrid(v, u, indexing="ij")  # (Hf, Wf)

        # Backproject per batch
        for b in range(B):
            fx, fy = intrinsics[b, 0, 0], intrinsics[b, 1, 1]
            cx, cy = intrinsics[b, 0, 2], intrinsics[b, 1, 2]
            x_cam = (uu - cx) / fx                      # (Hf, Wf)
            y_cam = (vv - cy) / fy                      # (Hf, Wf)
            # Depth per frame
            for t in range(Tprime):
                d = depth[b, t, 0]                       # (Hf, Wf)
                valid = d > 0
                X_cam = x_cam * d                        # (Hf, Wf)
                Y_cam = y_cam * d
                Z_cam = d

                # Transform to ego frame: P_ego = E @ [X, Y, Z, 1]
                pts_cam = torch.stack([X_cam, Y_cam, Z_cam, torch.ones_like(Z_cam)], dim=-1)
                pts_cam = pts_cam.reshape(-1, 4)         # (Hf*Wf, 4)
                pts_ego = (extrinsics[b] @ pts_cam.T).T   # (Hf*Wf, 4)

                # BEV cell: xy in meters, origin at ego, range [-50, +50]
                bev_x = ((pts_ego[:, 0] + self.bev_range) / self.bev_resolution).long()
                bev_y = ((pts_ego[:, 1] + self.bev_range) / self.bev_resolution).long()

                # Valid: in bev range, depth > 0
                in_bev = (bev_x >= 0) & (bev_x < self.bev_size) & \
                         (bev_y >= 0) & (bev_y < self.bev_size)
                mask = in_bev & valid.reshape(-1)

                # Scatter-add
                feat_flat = features[b, t].permute(1, 2, 0).reshape(-1, C)  # (Hf*Wf, C)
                valid_idx = mask.nonzero(as_tuple=True)[0]
                bev_accum[b, t, :, bev_y[valid_idx], bev_x[valid_idx]] += feat_flat[valid_idx].T
                bev_count[b, t, 0, bev_y[valid_idx], bev_x[valid_idx]] += 1
```

**Note**: the inner loops above are slow. For production, vectorize with `torch_scatter` or custom CUDA scatter. For a first implementation, the Python loop is acceptable (only called once per training step, cost amortized).

## BEVBackbone Implementation

```python
class BEVBackbone(nn.Module):
    def __init__(self, in_channels: int = 64, out_channels: int = 128):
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

    def forward(self, bev_lss):
        # bev_lss: (B, T', C_in, 200, 200)
        B, Tprime, C, H, W = bev_lss.shape
        x = bev_lss.reshape(B * Tprime, C, H, W)
        x = self.stem(x)
        x = self.blocks(x)
        x = self.out(x)
        return x.reshape(B, Tprime, -1, H, W)


class ResBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)
```

## BEVEncoder Composition

```python
class BEVEncoder(nn.Module):
    def __init__(self, in_channels=16, lss_channels=64, backbone_channels=128):
        super().__init__()
        self.lss = LSSEncoder(in_channels, lss_channels)
        self.backbone = BEVBackbone(lss_channels, backbone_channels)

    def forward(self, cam_features, cam_depths, cam_intrinsics, cam_extrinsics):
        lss_out = self.lss(cam_features, cam_depths, cam_intrinsics, cam_extrinsics)
        bev = self.backbone(lss_out)

        # Side output: splat density (proxy for learned depth, used in L_depth monitoring)
        # True supervised depth comes from BEVDepthHead applied to `bev` downstream
        bev_depth_monitor = lss_out.mean(dim=2, keepdim=True)  # (B, T', 1, 200, 200)

        return bev, bev_depth_monitor
```

## Tests

- `test_lss_encoder.py`:
  - Shape correctness
  - Backward flow
  - Behavior: all-zero depths → all-zero BEV
  - Behavior: features from a single camera with identity extrinsics → BEV has mass in expected region

- `test_bev_backbone.py`:
  - Shape
  - Receptive field: modifying one corner of input should only affect nearby output
  - Backward flow

- `test_bev_encoder.py`:
  - Full forward with synthetic batch
  - Shape contract
  - Memory usage characterization

## Pitfalls

1. **Temporal alignment**: `cam_features` is at T' (VAE compressed), `cam_depths` is at T. Make sure you downsample depth correctly (causal).
2. **Scaling of depth**: LiDAR depths in meters, BEV range in meters. Match units.
3. **Scatter correctness**: multiple 3D points can land in the same BEV cell. Use average (not max) to preserve multi-camera contribution.
4. **Memory during LSS**: the per-camera loop allocates `(Hf × Wf × 4)` float32 per batch. For (H=48, W=84), this is 16 KB per batch × 6 cameras × T' → fine. For larger resolutions, vectorize.
5. **Gradient flow**: `feature_proj` is learnable; ensure gradients flow back through the scatter. Custom `scatter_add_` in PyTorch supports autograd.
