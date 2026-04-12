# Module Spec: BEV Token Projector

**File**: `bev_wan/models/bev_token_projector.py`

## Purpose

Project BEV tokens from BEV feature dim (128) to Wan2.1 hidden dim (5120) so they can be consumed by perceiver cross-attention.

This is a simple linear layer. It exists as its own module only because:
- It's the interface between BEV world and Wan world
- The dim mapping is centralized (easier to tune later)

## Contract

```python
class BEVTokenProjector(nn.Module):
    def __init__(self, in_dim: int = 128, out_dim: int = 5120): ...

    def forward(self, tokens: Tensor) -> Tensor:
        """
        Args:
            tokens: (B, T', N, in_dim)
        Returns:
            (B, T', N, out_dim)
        """
```

## Implementation

```python
import torch.nn as nn


class BEVTokenProjector(nn.Module):
    def __init__(self, in_dim: int = 128, out_dim: int = 5120):
        super().__init__()
        self.norm = nn.LayerNorm(in_dim)
        self.proj = nn.Linear(in_dim, out_dim)
        # Initialize with small weights; large dim expansion benefits from scaled init
        nn.init.normal_(self.proj.weight, std=(1.0 / (in_dim ** 0.5)))
        nn.init.zeros_(self.proj.bias)

    def forward(self, tokens):
        return self.proj(self.norm(tokens))
```

## Tests

```python
def test_projector_shape():
    proj = BEVTokenProjector(in_dim=128, out_dim=512)
    x = torch.randn(2, 3, 100, 128)
    out = proj(x)
    assert out.shape == (2, 3, 100, 512)
```

## Pitfalls

- Omitting the LayerNorm can cause unstable gradients because BEV features have unknown magnitudes.
- If you later add multiple projectors (e.g., per camera), don't share their weights — each view benefits from specialized projection.
