# Module Spec: BEV Depth Head

**File**: `bev_wan/models/bev_depth_head.py`

## Purpose

A small convolutional head that reads BEV features and predicts a per-cell depth/occupancy map, supervised by LiDAR projected to BEV.

## Contract

```python
class BEVDepthHead(nn.Module):
    def __init__(
        self,
        in_channels: int = 128,   # BEV backbone output channels
        mode: str = "occupancy",  # "occupancy" or "max_height"
    ): ...

    def forward(
        self,
        bev_features: Tensor,  # (B, T', 128, 200, 200)
    ) -> Tensor:               # (B, T', 1, 200, 200)
```

## Implementation

```python
import torch
import torch.nn as nn


class BEVDepthHead(nn.Module):
    def __init__(self, in_channels: int = 128, mode: str = "occupancy"):
        super().__init__()
        self.mode = mode
        # Small 2-layer head
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, 64, 3, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 1, 1),
        )

    def forward(self, bev_features: torch.Tensor) -> torch.Tensor:
        B, Tprime, C, H, W = bev_features.shape
        x = bev_features.reshape(B * Tprime, C, H, W)
        out = self.head(x)

        if self.mode == "occupancy":
            out = torch.sigmoid(out)        # [0, 1]
        # For "max_height", leave as raw regression in meters

        return out.reshape(B, Tprime, 1, H, W)
```

## Modes

### `occupancy` (recommended for v1)

Predicts a probability per BEV cell: "is there anything here?"

- Output: sigmoid in [0, 1]
- Loss: BCE vs `(lidar_bev_gt > 0).float()`
- Stable early in training
- Doesn't require accurate depth supervision

### `max_height`

Predicts raw height (in meters) of the highest LiDAR return per cell.

- Output: unbounded real
- Loss: masked L1 vs `lidar_bev_gt` (mask = occupied cells)
- Richer signal but harder to learn
- Upgrade once `occupancy` stabilizes

## Tests

```python
def test_depth_head_shape():
    head = BEVDepthHead(in_channels=128, mode="occupancy")
    x = torch.randn(2, 3, 128, 200, 200)
    out = head(x)
    assert out.shape == (2, 3, 1, 200, 200)
    assert (out >= 0).all() and (out <= 1).all()  # sigmoid output

def test_depth_head_gradient():
    head = BEVDepthHead(in_channels=128)
    x = torch.randn(2, 3, 128, 200, 200, requires_grad=True)
    out = head(x)
    loss = out.mean()
    loss.backward()
    assert x.grad is not None
    assert any(p.grad is not None for p in head.parameters())
```

## Pitfalls

1. **GroupNorm vs BatchNorm**: with batch size 1 per GPU, BatchNorm2d statistics are unreliable. Use GroupNorm or LayerNorm.
2. **Sigmoid saturation**: if BEV features are very large in magnitude, sigmoid saturates and gradients vanish. The preceding LayerNorm in BEV backbone helps, but watch loss curves early.
