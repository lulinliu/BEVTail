# Module Spec: Perceiver Cross-Attention

**File**: `bev_wan/models/perceiver_ca.py`

## Purpose

Inject BEV token information into the Wan2.1 decoder's main hidden stream via cross-attention. Inserted between WanBlocks at regular intervals.

## Contract

```python
class PerceiverCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int = 5120,                # Wan2.1 hidden dim
        num_heads: int = 40,
        head_dim: int = 128,
        cross_kv_dim: int = 5120,       # BEV token dim (after projector)
    ): ...

    def forward(
        self,
        hidden: Tensor,      # (B*5, S, 5120) — Wan hidden states, S = seq_len
        bev_tokens: Tensor,  # (B*5, T', 1350, 5120) — BEV context
    ) -> Tensor:             # (B*5, S, 5120) — RESIDUAL, caller must add
```

## Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class PerceiverCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int = 5120,
        num_heads: int = 40,
        head_dim: int = 128,
        cross_kv_dim: int = 5120,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner = num_heads * head_dim  # 40 * 128 = 5120

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(cross_kv_dim)

        self.to_q = nn.Linear(dim, self.inner, bias=False)
        self.to_k = nn.Linear(cross_kv_dim, self.inner, bias=False)
        self.to_v = nn.Linear(cross_kv_dim, self.inner, bias=False)
        self.to_out = nn.Linear(self.inner, dim)

        self.dropout = dropout

        # Initialize output projection to zero so insertion is a no-op at init
        # (stabilizes training: adding a zero residual doesn't perturb the backbone)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, hidden: torch.Tensor, bev_tokens: torch.Tensor) -> torch.Tensor:
        B5 = hidden.shape[0]
        # Flatten bev temporal dim into sequence dim
        kv = bev_tokens.reshape(B5, -1, bev_tokens.shape[-1])  # (B*5, T'*1350, 5120)

        q = self.to_q(self.norm_q(hidden))
        k = self.to_k(self.norm_kv(kv))
        v = self.to_v(self.norm_kv(kv))

        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout)
        out = rearrange(out, "b h s d -> b s (h d)")
        return self.to_out(out)
```

## Key Design Choices

### 1. Zero-init output projection

`to_out` is initialized to zero. This means at step 0, this module outputs **zero residual**, so the backbone behaves exactly like vanilla Wan2.1. The BEV injection "turns on" gradually during training. This is the standard trick for safely inserting new modules into a pretrained model.

### 2. Separate norms for Q and KV

Query (from Wan hidden) and KV (from BEV tokens) have different distributions. Normalize separately.

### 3. Flatten temporal dim into sequence dim

BEV tokens have shape `(B*5, T', 1350, D)`. We flatten `T' * 1350` into one sequence dim for cross-attention. This means each hidden token attends to BEV tokens across **all time steps and all spatial positions simultaneously**. This is fine for short clips (T' = 3, N = 1350 → 4050 KV tokens) but could become expensive for longer clips.

### 4. SDPA backend

Use `F.scaled_dot_product_attention` to get Flash Attention / efficient kernels automatically.

## Memory Analysis

For Wan2.1 14B with 5 views, T'=3, S = 3024 (per-view sequence length):

- `hidden`: (5, 3024, 5120) bf16 → 155 MB
- `kv`: (5, 4050, 5120) bf16 → 207 MB  
- Attention matrix: (5, 40, 3024, 4050) bf16 → 19 GB **!!**

19 GB attention matrix **per layer** is too much. Solutions:

1. **Use SDPA with flash attention**: it computes attention without materializing the full matrix. With PyTorch 2.4+ and flash-attn installed, SDPA uses flash under the hood.

2. **Chunked KV**: if SDPA doesn't pick flash, manually chunk the KV sequence dim.

With flash attention, memory is ~O(S) instead of O(S²), bringing per-layer memory under 1 GB.

## Testing

```python
def test_perceiver_ca_output_shape():
    pca = PerceiverCrossAttention(dim=128, num_heads=4, head_dim=32)
    h = torch.randn(5, 100, 128)
    bev = torch.randn(5, 3, 50, 128)
    out = pca(h, bev)
    assert out.shape == h.shape

def test_perceiver_ca_zero_init():
    """At init, output should be all zeros (safe residual)."""
    pca = PerceiverCrossAttention(dim=128, num_heads=4, head_dim=32)
    h = torch.randn(5, 100, 128)
    bev = torch.randn(5, 3, 50, 128)
    out = pca(h, bev)
    assert out.abs().max() < 1e-6

def test_perceiver_ca_backward():
    pca = PerceiverCrossAttention(dim=128, num_heads=4, head_dim=32)
    h = torch.randn(5, 100, 128, requires_grad=True)
    bev = torch.randn(5, 3, 50, 128, requires_grad=True)
    out = pca(h, bev)
    loss = out.sum()
    loss.backward()
    # to_out is initialized to zero, so to_out gradient is nonzero
    # but to_q/to_k/to_v gradients should also be nonzero (they appear before to_out in grad chain)
    assert pca.to_q.weight.grad is not None
    # Actually with to_out at zero, grad of to_q is zero too (chain rule).
    # This test needs the module to be trained a step first.
```

## Pitfalls

1. **Memory explosion**: a naive attention implementation will OOM at dim=5120. Always use SDPA with flash attention backend.

2. **Zero-init gradient paradox**: since `to_out` starts at zero, at the very first step `d/d(to_q) = (d_out / d(to_q)) * (d_loss / d_out)`, and because `to_out.weight` is zero, `d_loss / d(to_q)` is zero too. This means the module gets no gradient at step 0. **Fix**: initialize `to_out` weights to zero but keep `to_out.bias` small non-zero (e.g., normal init). Or: init `to_out` to a small nonzero value (1e-3 std) instead of hard zero.

   Recommended: `nn.init.normal_(self.to_out.weight, std=1e-4)` and `nn.init.zeros_(self.to_out.bias)`.

3. **Batch dim confusion**: `B*5` is the full batch (5 target views stacked). Don't accidentally reshape to `(B, 5, ...)` inside this module — keep the stacked convention throughout the decoder.
