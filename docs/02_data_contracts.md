# 02. Data Contracts

> **Rule**: every tensor that crosses a module boundary has a declared shape, dtype, and device. No exceptions. If a module needs to transform one to another, it does so internally.

## 1. Global Constants

```python
# config/constants.py

# Video / image dimensions
H = 384                      # full-resolution height
W = 672                      # full-resolution width
T = 8                        # number of RGB frames per sample
T_LATENT = 3                 # Wan-VAE temporal compression: T=8 → T'=3
                             # formula: T_LATENT = (T - 1) // 4 + 1
                             # (verify against Wan-VAE config on load)

# Wan-VAE spec
VAE_LATENT_CHANNELS = 16
VAE_SPATIAL_COMPRESSION = 8
LATENT_H = H // VAE_SPATIAL_COMPRESSION   # 48
LATENT_W = W // VAE_SPATIAL_COMPRESSION   # 84

# Wan2.1 14B transformer
WAN_INNER_DIM = 5120
WAN_NUM_BLOCKS = 40
WAN_NUM_HEADS = 40
WAN_HEAD_DIM = 128
WAN_PATCH_SIZE = (1, 2, 2)   # (t, h, w) patch for patch embed
                              # verify on load

# umT5 text encoder
UMT5_DIM = 4096              # verify on load
MAX_TEXT_LEN = 256

# BEV grid
BEV_RANGE = 50.0             # meters, symmetric around ego
BEV_RESOLUTION = 0.5         # meters per cell
BEV_GRID_SIZE = int(2 * BEV_RANGE / BEV_RESOLUTION)  # 200
BEV_LSS_CHANNELS = 64
BEV_BACKBONE_CHANNELS = 128

# Frustum sampling
FRUSTUM_GRID_H = 30
FRUSTUM_GRID_W = 45
FRUSTUM_DEPTH_BINS = [5.0, 15.0, 30.0, 50.0]
NUM_FRUSTUM_TOKENS = FRUSTUM_GRID_H * FRUSTUM_GRID_W  # 1350

# Camera pose
POSE_FLAT_DIM = 25           # 16 (4x4 extr) + 9 (3x3 intr)

# Camera rig
NUM_CAMERAS = 6              # total cameras
NUM_TARGET_VIEWS = 5         # cameras 1-5 (front is source only)
SOURCE_CAM_IDX = 0
TARGET_CAM_INDICES = [1, 2, 3, 4, 5]
CAMERA_NAMES = [
    "front", "front_left", "front_right",
    "rear_left", "rear_right", "rear",
]

# View graph edges (camera id pairs)
VIEW_GRAPH_EDGES = [
    (0, 1), (0, 2),
    (1, 3), (2, 4),
    (3, 5), (4, 5),
]
VIEW_GRAPH_MIN_OVERLAP_CELLS = 100
```

## 2. Dataset `__getitem__` Contract

**Class**: `SixCamBEVDataset` (in `bev_wan/training/dataset.py`)

**Returns a dict**:

| Key | Shape | Dtype | Device | Notes |
|---|---|---|---|---|
| `uuid` | str | — | — | metadata |
| `all_frames` | `(6, 8, 3, 384, 672)` | `float32` | CPU | RGB in `[0, 1]` |
| `all_depths` | `(6, 8, 1, 384, 672)` | `float32` | CPU | LiDAR-projected depth (meters); 0 = no LiDAR hit |
| `all_intrinsics` | `(6, 3, 3)` | `float32` | CPU | scaled to (H, W) via runtime scaling |
| `all_extrinsics` | `(6, 4, 4)` | `float32` | CPU | sensor-to-vehicle |
| `source_frames` | `(1, 8, 3, 384, 672)` | `float32` | CPU | = `all_frames[0:1]` |
| `target_frames` | `(5, 8, 3, 384, 672)` | `float32` | CPU | = `all_frames[1:6]` |
| `target_intrinsics` | `(5, 3, 3)` | `float32` | CPU | = `all_intrinsics[1:6]` |
| `target_extrinsics` | `(5, 4, 4)` | `float32` | CPU | = `all_extrinsics[1:6]` |
| `lidar_bev_gt` | `(8, 1, 200, 200)` | `float32` | CPU | BEV max-height or occupancy |
| `text_emb` | `(256, 4096)` | `bfloat16` | CPU | precomputed umT5 embedding |
| `text_attention_mask` | `(256,)` | `bool` | CPU | valid token mask |

**Ordering convention**: cameras are in the order `[front, front_left, front_right, rear_left, rear_right, rear]` consistently across `all_*` tensors.

## 3. Collate Output Contract

**Function**: `collate_6cam_wan(samples: list[dict]) -> dict`

Simply stacks each tensor along a new batch dimension (dim 0). After collation, shapes become:

| Key | Shape |
|---|---|
| `all_frames` | `(B, 6, 8, 3, 384, 672)` |
| `all_depths` | `(B, 6, 8, 1, 384, 672)` |
| `all_intrinsics` | `(B, 6, 3, 3)` |
| `all_extrinsics` | `(B, 6, 4, 4)` |
| `target_frames` | `(B, 5, 8, 3, 384, 672)` |
| `target_intrinsics` | `(B, 5, 3, 3)` |
| `target_extrinsics` | `(B, 5, 4, 4)` |
| `lidar_bev_gt` | `(B, 8, 1, 200, 200)` |
| `text_emb` | `(B, 256, 4096)` |
| `text_attention_mask` | `(B, 256)` |
| `uuid` | `list[str]` of length B |

## 4. VAE Encode Contract

**Class**: `WanVAEBridge` (`bev_wan/models/wan_vae.py`)

```python
def encode(self, video: Tensor) -> Tensor:
    """
    Args:
        video: (N, 3, T, H, W) in [0, 1] or [-1, 1]
               (see scaling policy below)
    Returns:
        latent: (N, 16, T', H/8, W/8)
                T' = (T - 1) // 4 + 1
    """

def decode(self, latent: Tensor) -> Tensor:
    """
    Args:
        latent: (N, 16, T', H/8, W/8)
    Returns:
        video: (N, 3, T, H, W) in [0, 1]
    """
```

### Scaling policy

Wan-VAE expects input in `[-1, 1]` internally, but `Dataset` produces `[0, 1]`. The `WanVAEBridge` handles conversion:

```python
# Inside encode:
video = video * 2.0 - 1.0  # [0,1] → [-1,1]
# ...encode...
latent = latent * vae.scale_factor  # normalize latent magnitudes

# Inside decode:
latent = latent / vae.scale_factor
# ...decode...
video = (video + 1.0) / 2.0  # [-1,1] → [0,1]
```

`vae.scale_factor` is read from Wan-VAE's config on load.

## 5. Text Encoder Contract

**Class**: `UMT5TextEncoder` (`bev_wan/models/umt5_bridge.py`)

```python
def encode(self, prompts: list[str]) -> tuple[Tensor, Tensor]:
    """
    Args:
        prompts: list of B strings
    Returns:
        text_emb: (B, max_len=256, 4096)   bfloat16
        attention_mask: (B, 256)            bool
    """
```

### Precomputation strategy

Since text prompts are largely static ("driving scene from 6-camera rig, daytime"), we **precompute** embeddings **offline**:

```python
# scripts/precompute_text_emb.py
prompts = {
    "default": "driving scene from 6-camera rig, daytime, urban environment",
    "rainy":   "driving scene from 6-camera rig, rainy conditions",
    ...
}

encoder = UMT5TextEncoder(checkpoint_path)
for name, prompt in prompts.items():
    emb, mask = encoder.encode([prompt])
    torch.save({"emb": emb[0], "mask": mask[0]}, f"text_cache/{name}.pt")
```

The Dataset attaches one of these to each sample. This removes umT5 from the training memory budget entirely.

## 6. BEV Encoder Input/Output Contract

**Class**: `BEVEncoder` (`bev_wan/models/bev_encoder.py`)

```python
def forward(
    self,
    cam_features: Tensor,     # (B, 6, T', 16, H/8, W/8)
    cam_depths: Tensor,       # (B, 6, T,  1,  H,   W)
    cam_intrinsics: Tensor,   # (B, 6, 3, 3)
    cam_extrinsics: Tensor,   # (B, 6, 4, 4)
) -> tuple[Tensor, Tensor]:
    """
    Returns:
        bev_features: (B, T', 128, 200, 200)
        bev_depth:    (B, T', 1,   200, 200)   # learned depth map, for depth head
    """
```

### Temporal alignment

`cam_features` is at T' (VAE-compressed temporal), but `cam_depths` is at T (frame-wise). Internal policy:

- Downsample depth temporally by taking every 4th frame (causal): `cam_depths[..., ::4, :, :, :]` → `(B, 6, T', 1, H, W)`
- Downsample depth spatially to `H/8 × W/8` via avg-pool: → `(B, 6, T', 1, H/8, W/8)`
- Use this downsampled depth in the LSS lift step

### Feature stats

After LSS + BEV backbone, the `bev_features` output values are **arbitrary** (not bounded). The downstream frustum sampler should not assume any range.

## 7. Frustum Sampler Contract

**Class**: `FrustumSampler` (`bev_wan/models/frustum_sampler.py`)

```python
def forward(
    self,
    bev_features: Tensor,        # (B, T', 128, 200, 200)
    cam_intrinsics: Tensor,      # (B, 3, 3)
    cam_extrinsics: Tensor,      # (B, 4, 4)
    image_size: tuple[int, int], # (H, W) = (384, 672)
) -> Tensor:
    """
    Returns:
        tokens: (B, T', 1350, 128)
                tokens are sampled from BEV at frustum grid locations,
                then depth-bins are attention-collapsed to 1 per pixel.
    """
```

### Frustum grid coordinates

Pixel coordinates **must span the full image**, not `[0, grid_w)`:

```python
u = torch.linspace(0, W - 1, FRUSTUM_GRID_W, device=device)  # (45,)
v = torch.linspace(0, H - 1, FRUSTUM_GRID_H, device=device)  # (30,)
```

## 8. BEV Token Projector Contract

**Class**: `BEVTokenProjector` (`bev_wan/models/bev_token_projector.py`)

```python
class BEVTokenProjector(nn.Module):
    def __init__(self, in_dim=128, out_dim=5120):
        self.proj = nn.Linear(in_dim, out_dim)

    def forward(self, tokens):
        # tokens: (B, T', N, in_dim)
        return self.proj(tokens)  # (B, T', N, out_dim)
```

Stack 5 views along batch dim:

```python
bev_tokens_all = []
for v in TARGET_CAM_INDICES:
    t_v = frustum_sampler(bev, K[:, v], E[:, v], (H, W))  # (B, T', N, 128)
    t_v = projector(t_v)                                  # (B, T', N, 5120)
    bev_tokens_all.append(t_v)
bev_tokens = torch.cat(bev_tokens_all, dim=0)             # (B*5, T', N, 5120)
```

## 9. Pose MLP Contract

**Class**: `PoseMLP` (`bev_wan/models/pose_mlp.py`)

```python
class PoseMLP(nn.Module):
    def __init__(self, in_dim=25, hidden_dim=512, out_dim=5120):
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, pose_25d):
        # pose_25d: (B*5, 25)
        return self.mlp(pose_25d)  # (B*5, 5120)
```

### Pose composition

```python
# (B, 5, 4, 4) + (B, 5, 3, 3) → (B*5, 25)
pose_25d = torch.cat([
    target_extrinsics.view(B, 5, 16),
    target_intrinsics.view(B, 5, 9),
], dim=-1).view(B * 5, 25)
```

## 10. Perceiver Cross-Attention Contract

**Class**: `PerceiverCrossAttention` (`bev_wan/models/perceiver_ca.py`)

```python
class PerceiverCrossAttention(nn.Module):
    def __init__(self, dim=5120, num_heads=40, head_dim=128):
        ...

    def forward(
        self,
        hidden: Tensor,       # (B*5, S, 5120)  S = T'*48*84 / patch(H)*patch(W)
        bev_tokens: Tensor,   # (B*5, T', 1350, 5120)
    ) -> Tensor:
        """
        Returns residual (same shape as hidden).
        """
```

### Token flattening

`bev_tokens` has a temporal dimension. The cross-attention flattens it:

```python
B5, Tprime, N, D = bev_tokens.shape
kv = bev_tokens.reshape(B5, Tprime * N, D)  # (B*5, T'*1350, 5120)
```

`hidden` is already flattened spatially. Matching is straightforward — we're doing standard cross-attention, sequence positions are implicit.

## 11. Cross-View Exchange Contract

**Class**: `CrossViewExchange` (`bev_wan/models/cross_view_exchange.py`)

```python
class CrossViewExchange(nn.Module):
    def __init__(self, dim=5120, num_summary_tokens=64, num_heads=8):
        ...

    def forward(self, hidden: Tensor, num_views: int = 5) -> Tensor:
        """
        Args:
            hidden: (B*num_views, S, 5120)
        Returns:
            (B*num_views, S, 5120)  residual
        """
```

## 12. Depth Head Contract

**Class**: `BEVDepthHead` (`bev_wan/models/bev_depth_head.py`)

```python
class BEVDepthHead(nn.Module):
    def __init__(self, in_channels=128):
        self.head = nn.Conv2d(in_channels, 1, 1)

    def forward(self, bev_features):
        # bev_features: (B, T', 128, 200, 200)
        B, Tp, C, H, W = bev_features.shape
        x = bev_features.reshape(B * Tp, C, H, W)
        d = self.head(x).reshape(B, Tp, 1, H, W)
        return d
```

## 13. Convention Summary

- **Shapes**: all tensors are declared with explicit dimensions.
- **Dtypes**: float32 for geometric computation (intrinsics, extrinsics, coordinates); bfloat16 for forward/backward through models; fp32 for optimizer states and loss accumulation.
- **Device**: everything moves to `cuda` at the start of `forward` in `compute_loss`. Dataset stays on CPU.
- **Batch dim**: `B` = UUIDs per GPU batch; `B*5` = stacked target views.
- **Temporal dim**: `T` = raw RGB frames, `T'` = VAE latent temporal.
- **Ordering**: cameras in the fixed order `[front, front_left, front_right, rear_left, rear_right, rear]`.
