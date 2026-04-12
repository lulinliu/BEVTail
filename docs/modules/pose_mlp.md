# Module Spec: Camera Pose MLP

**File**: `bev_wan/models/pose_mlp.py`

## Purpose

Embed each target camera's pose (extrinsics + intrinsics) as a 5120-dim vector that is added to the Wan hidden states. This tells the decoder "you are generating camera X" so it can produce view-specific content.

## Contract

```python
class PoseMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 25,          # 16 (4x4 extr) + 9 (3x3 intr)
        hidden_dim: int = 512,
        out_dim: int = 5120,       # Wan hidden dim
    ): ...

    def forward(self, pose_25d: Tensor) -> Tensor:
        """
        Args:
            pose_25d: (B*5, 25)
        Returns:
            pose_emb: (B*5, 5120)
        """
```

## Input Construction

The 25-dim vector is built from the target cameras:

```python
def build_pose_25d(target_extrinsics: Tensor, target_intrinsics: Tensor) -> Tensor:
    """
    Args:
        target_extrinsics: (B, 5, 4, 4)
        target_intrinsics: (B, 5, 3, 3)
    Returns:
        pose_25d: (B*5, 25)
    """
    B, V = target_extrinsics.shape[:2]
    ext_flat = target_extrinsics.reshape(B, V, 16)  # (B, 5, 16)
    int_flat = target_intrinsics.reshape(B, V, 9)   # (B, 5, 9)
    pose = torch.cat([ext_flat, int_flat], dim=-1)  # (B, 5, 25)
    return pose.reshape(B * V, 25)
```

## Implementation

```python
import torch
import torch.nn as nn


class PoseMLP(nn.Module):
    def __init__(self, in_dim: int = 25, hidden_dim: int = 512, out_dim: int = 5120):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        # Zero-init the last layer so initial pose contribution is zero
        nn.init.normal_(self.mlp[-1].weight, std=1e-4)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, pose_25d: torch.Tensor) -> torch.Tensor:
        return self.mlp(pose_25d)
```

## How to Use in the Decoder

After patch embedding, add the pose embedding to all token positions:

```python
# Inside WanBEVDecoder.forward:
hidden = self.wan.patch_embedding(noisy_latents)    # (B*5, S, 5120)
pose_emb = self.pose_mlp(pose_25d)                  # (B*5, 5120)
hidden = hidden + pose_emb.unsqueeze(1)             # broadcast to all S tokens
```

## Why Not AdaLN-Zero Modulation?

The more sophisticated pattern is **adaptive layer norm modulation** (as in DiT):

```python
# Alternative: per-layer modulation
# For each WanBlock, shift/scale by pose_emb
shift, scale = pose_to_shift_scale(pose_emb)
hidden = norm(hidden) * (1 + scale) + shift
```

This gives pose stronger control per layer. We skip it in v1 for simplicity (one pose-emb add at start). If quality is insufficient, upgrade to AdaLN-Zero modulation across blocks.

## Normalization of Inputs

The raw extrinsics have values like `(x=0.5, y=-0.3, z=1.2)` in meters. Intrinsics have values like `(fx=500, cx=336, cy=192)`. These are on very different scales.

**Normalize before feeding into MLP**:

```python
def normalize_pose_25d(pose_25d: Tensor) -> Tensor:
    """
    Normalize pose values to roughly [-1, 1] range.
    """
    # Extrinsics: 4x4 matrix. Rotation part ~[-1, 1] naturally; translation ~[-2, 2] m
    # Intrinsics: 3x3. fx, fy ~500-2000; cx, cy ~200-400
    # We can z-score using precomputed stats, or just divide by rough magnitude:
    ext = pose_25d[:, :16].clone()
    int_part = pose_25d[:, 16:].clone()

    # Scale intrinsics down by 1000 to match extrinsics scale
    int_part = int_part / 1000.0

    return torch.cat([ext, int_part], dim=-1)
```

Or better: **learn the normalization** via a preceding `nn.BatchNorm1d(25)` — but BN is unstable for small batches, so use `nn.LayerNorm(25)` instead.

**Recommended**:

```python
class PoseMLP(nn.Module):
    def __init__(self, in_dim=25, hidden_dim=512, out_dim=5120):
        super().__init__()
        self.input_norm = nn.LayerNorm(in_dim)  # absorbs input scale
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.normal_(self.mlp[-1].weight, std=1e-4)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, pose_25d):
        return self.mlp(self.input_norm(pose_25d))
```

## Tests

```python
def test_pose_mlp_shape():
    mlp = PoseMLP(in_dim=25, hidden_dim=64, out_dim=128)
    x = torch.randn(5, 25)
    out = mlp(x)
    assert out.shape == (5, 128)

def test_pose_mlp_distinguishes_views():
    """Different poses should produce different embeddings."""
    mlp = PoseMLP(in_dim=25, hidden_dim=64, out_dim=128)
    pose_a = torch.randn(1, 25)
    pose_b = torch.randn(1, 25)
    # Warm-up: nonzero output after some training
    # (use SGD step to move weights from zero init)
    # ... warm up steps ...
    assert not torch.allclose(mlp(pose_a), mlp(pose_b))

def test_pose_mlp_zero_init_output():
    mlp = PoseMLP(in_dim=25, hidden_dim=64, out_dim=128)
    x = torch.randn(5, 25)
    out = mlp(x)
    # Output should be near zero at init (small random due to 1e-4 std)
    assert out.abs().max() < 0.1
```

## Pitfalls

1. **Input scale**: without LayerNorm or explicit normalization, the raw 25-dim input has very different magnitudes across channels, which destabilizes the MLP.
2. **Extrinsics form**: the 4×4 extrinsics matrix's last row is `[0, 0, 0, 1]` — constant, wastes 4 of your 16 dims. Consider flattening only the top 3 rows: `12 + 9 = 21` dims. For v1 we keep all 25 (simpler) but this is a future optimization.
3. **Intrinsics matching resolution**: the intrinsics in the dataset must be at the same image resolution you're training at (384×672). If they're at original (1920×1080), they're 2.85x larger and might dominate the input.
