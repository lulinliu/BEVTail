# Module Spec: Frustum Sampler

**File**: `bev_wan/models/frustum_sampler.py`

## Purpose

Given a BEV world state and a target camera's intrinsics + extrinsics, produce a set of camera-specific tokens by sampling the BEV at 3D points inside the camera's viewing frustum.

## Input / Output Contract

```python
def forward(
    bev_features: Tensor,       # (B, T', 128, 200, 200)
    cam_intrinsics: Tensor,     # (B, 3, 3)
    cam_extrinsics: Tensor,     # (B, 4, 4)
    image_size: tuple[int, int], # (H, W) of the target image in pixels
) -> Tensor:                    # (B, T', N_tokens=1350, 128)
```

## Critical Design Detail: Full-Image Pixel Grid

This is the **#1 bug fix** from the existing 6cam BEV worktree. Pixel coordinates must span the **full target image**, not `[0, grid_w)`.

```python
# CORRECT
u_coords = torch.linspace(0, W - 1, FRUSTUM_GRID_W, device=device)  # e.g. 672 wide
v_coords = torch.linspace(0, H - 1, FRUSTUM_GRID_H, device=device)  # e.g. 384 tall

# WRONG (seen in old worktree)
u_coords = torch.arange(FRUSTUM_GRID_W, dtype=torch.float32)  # only covers 0..44 pixels!
```

## Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

FRUSTUM_GRID_H = 30
FRUSTUM_GRID_W = 45
FRUSTUM_DEPTH_BINS = [5.0, 15.0, 30.0, 50.0]


class FrustumSampler(nn.Module):
    def __init__(
        self,
        bev_channels: int = 128,
        grid_h: int = FRUSTUM_GRID_H,
        grid_w: int = FRUSTUM_GRID_W,
        depth_bins: list[float] = FRUSTUM_DEPTH_BINS,
        bev_range: float = 50.0,
        bev_resolution: float = 0.5,
    ):
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.register_buffer(
            "depth_bins",
            torch.tensor(depth_bins, dtype=torch.float32)
        )
        self.bev_range = bev_range
        self.bev_resolution = bev_resolution
        self.bev_size = int(2 * bev_range / bev_resolution)

        # Attention collapse over depth bins
        # Given (B, T', 30, 45, num_bins, C_bev), produce (B, T', 30, 45, C_bev)
        # Use a small MLP to produce per-bin weights
        self.depth_attention = nn.Sequential(
            nn.Linear(bev_channels, 64),
            nn.SiLU(),
            nn.Linear(64, 1),  # per-bin score
        )

    def forward(self, bev_features, cam_intrinsics, cam_extrinsics, image_size):
        B, Tprime, C, Hb, Wb = bev_features.shape
        H, W = image_size
        device = bev_features.device

        # 1. Build pixel grid spanning full image
        u = torch.linspace(0, W - 1, self.grid_w, device=device)
        v = torch.linspace(0, H - 1, self.grid_h, device=device)
        vv, uu = torch.meshgrid(v, u, indexing="ij")  # (grid_h, grid_w)

        # 2. Backproject each (u, v, d) to 3D in camera frame
        # For each depth bin, compute 3D ego point → BEV cell
        all_tokens = []  # list of (B, T', grid_h*grid_w, C)

        K_inv = torch.inverse(cam_intrinsics)  # (B, 3, 3)

        # Pixel coords homogeneous: (grid_h*grid_w, 3)
        pix_coords = torch.stack([uu.flatten(), vv.flatten(),
                                   torch.ones_like(uu.flatten())], dim=-1)  # (N_pix, 3)
        # (B, N_pix, 3)
        pix_coords_batch = pix_coords.unsqueeze(0).expand(B, -1, -1)

        per_bin_tokens = []
        for depth_value in self.depth_bins:
            # P_cam = K_inv @ [u, v, 1] * d
            P_cam = torch.einsum("bij,bnj->bni", K_inv, pix_coords_batch) * depth_value
            # (B, N_pix, 3)

            # Homogeneous
            P_cam_h = torch.cat([P_cam, torch.ones_like(P_cam[..., :1])], dim=-1)
            # (B, N_pix, 4)

            # Transform to ego
            P_ego = torch.einsum("bij,bnj->bni", cam_extrinsics, P_cam_h)  # (B, N_pix, 4)

            # BEV cell in normalized [-1, 1] for grid_sample
            bev_x = (P_ego[..., 0] + self.bev_range) / self.bev_resolution  # in [0, bev_size]
            bev_y = (P_ego[..., 1] + self.bev_range) / self.bev_resolution
            # Normalize to [-1, 1] for grid_sample
            bev_x_norm = 2 * bev_x / (self.bev_size - 1) - 1
            bev_y_norm = 2 * bev_y / (self.bev_size - 1) - 1

            # Assemble sampling grid: (B, 1, N_pix, 2)
            sample_grid = torch.stack([bev_x_norm, bev_y_norm], dim=-1).unsqueeze(1)
            # (B, 1, N_pix, 2)

            # BEV features flattened over time for sampling
            # Sample each time step
            bev_flat = bev_features.reshape(B * Tprime, C, Hb, Wb)
            sample_grid_expanded = sample_grid.unsqueeze(1).expand(-1, Tprime, -1, -1, -1)
            sample_grid_flat = sample_grid_expanded.reshape(B * Tprime, 1, -1, 2)

            sampled = F.grid_sample(
                bev_flat, sample_grid_flat,
                mode="bilinear", align_corners=True,
                padding_mode="zeros",
            )  # (B*T', C, 1, N_pix)

            sampled = sampled.squeeze(2).permute(0, 2, 1)  # (B*T', N_pix, C)
            sampled = sampled.reshape(B, Tprime, -1, C)     # (B, T', N_pix, C)
            per_bin_tokens.append(sampled)

        # Stack across depth bins: (B, T', N_pix, num_bins, C)
        tokens_depth = torch.stack(per_bin_tokens, dim=-2)

        # 3. Attention-collapse over depth bins
        scores = self.depth_attention(tokens_depth).squeeze(-1)  # (B, T', N_pix, num_bins)
        weights = F.softmax(scores, dim=-1)
        tokens = (tokens_depth * weights.unsqueeze(-1)).sum(dim=-2)
        # (B, T', N_pix, C) = (B, T', 1350, 128)

        return tokens
```

## Tests

See `tests/unit/test_frustum_sampler.py`. Key tests:

1. **Output shape**: `(B, T', 1350, 128)`
2. **Full-image coverage**: if you mark a single BEV cell at a known (x, y) and compute what pixel it should project to, the sampled token at that pixel should contain the marker value.
3. **Determinism**: same inputs produce same outputs (no randomness).
4. **Gradient flow**: gradients reach `depth_attention` parameters.
5. **Identity check**: if BEV is uniform (all features equal), all tokens should be equal (up to depth attention).

## Pitfalls

1. **Coordinate confusion**: camera frame vs ego frame vs BEV cell indices. Use explicit names (`P_cam`, `P_ego`, `bev_xy`) to avoid mix-ups.
2. **grid_sample alignment**: `align_corners=True` matches our BEV cell center convention. If you use `align_corners=False`, the math differs.
3. **Padding mode**: `zeros` means points outside BEV get zero features. `reflection` or `border` would be wrong here.
4. **Depth bin choice**: [5, 15, 30, 50] meters covers typical driving range. For closer objects (<5m), add another bin. For highway (>50m), extend.
