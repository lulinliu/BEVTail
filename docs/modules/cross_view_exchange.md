# Module Spec: Cross-View Exchange

**File**: `bev_wan/models/cross_view_exchange.py`

## Purpose

Allow the 5 target views to share information with each other during generation. Without this, each view denoises independently and may produce inconsistent content (e.g., same car appearing in different colors in front_left vs front_right).

Inserted at a few (5) deep points in the Wan decoder.

## Contract

```python
class CrossViewExchange(nn.Module):
    def forward(
        self,
        hidden: Tensor,  # (B*num_views, S, 5120)
        num_views: int = 5,
    ) -> Tensor:         # (B*num_views, S, 5120) residual
```

## Algorithm

Instead of full pairwise attention across views (too expensive), we use **summary tokens**:

1. Each view produces a small number of **summary tokens** (~64) via learned pooling
2. All views' summaries are concatenated → global summary bank (5 × 64 = 320 tokens)
3. Each view cross-attends over this global summary bank

This is O(S × 320) per layer, vs O(S² × 5²) for pairwise.

## Implementation

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CrossViewExchange(nn.Module):
    def __init__(
        self,
        dim: int = 5120,
        num_summary_tokens: int = 64,
        num_heads: int = 8,
    ):
        super().__init__()
        self.dim = dim
        self.num_summary_tokens = num_summary_tokens
        self.num_heads = num_heads

        # Learned pool: produce K summary tokens per view by attending over the view's tokens
        self.summary_pool = nn.Linear(dim, num_summary_tokens)

        # Cross attention: Q = each view's hidden, KV = all views' summaries
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)

        # Zero-init output (safe residual at start)
        nn.init.normal_(self.to_out.weight, std=1e-4)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, hidden: torch.Tensor, num_views: int = 5) -> torch.Tensor:
        """
        Args:
            hidden: (B*num_views, S, dim)
        Returns:
            (B*num_views, S, dim) residual
        """
        B_total, S, D = hidden.shape
        assert B_total % num_views == 0
        B = B_total // num_views

        # Reshape to (B, num_views, S, D)
        x = hidden.view(B, num_views, S, D)

        # 1. Per-view summary pool
        #    weights: (B, num_views, S, num_summary_tokens)
        weights = self.summary_pool(x).softmax(dim=2)
        # (B, num_views, S, K)
        summaries = torch.einsum("bvsk,bvsd->bvkd", weights, x)
        # (B, num_views, num_summary_tokens=K, D)

        # 2. Concatenate all views' summaries: (B, num_views * K, D)
        all_summaries = summaries.reshape(B, num_views * self.num_summary_tokens, D)

        # 3. Each view cross-attends over all_summaries
        q = self.to_q(self.norm_q(x.view(B * num_views, S, D)))
        kv = all_summaries                                                     # (B, V*K, D)
        k_in = self.to_k(self.norm_kv(kv))
        v_in = self.to_v(self.norm_kv(kv))

        # Broadcast KV to each view:
        # (B, V*K, D) → expand to (B, num_views, V*K, D) → reshape (B*V, V*K, D)
        k_in = k_in.unsqueeze(1).expand(B, num_views, -1, D).reshape(B * num_views, -1, D)
        v_in = v_in.unsqueeze(1).expand(B, num_views, -1, D).reshape(B * num_views, -1, D)

        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k_in = rearrange(k_in, "b s (h d) -> b h s d", h=self.num_heads)
        v_in = rearrange(v_in, "b s (h d) -> b h s d", h=self.num_heads)

        out = F.scaled_dot_product_attention(q, k_in, v_in)
        out = rearrange(out, "b h s d -> b s (h d)")
        return self.to_out(out)
```

## Memory Analysis

With 5 views, K=64 summaries each → KV bank is 320 tokens. Per-view Q is S=3024 tokens.

Per-layer attention memory: O(num_heads × S × 320) = manageable (~50 MB with dim=5120).

Total memory across 5 exchange layers: ~250 MB. Negligible compared to the 14B frozen weights.

## Design Rationale

### Why summary tokens, not full attention?

Full cross-view attention would be `(B*V, S, V*S)` = `(5, 3024, 15120)` per layer. That's ~1.8B attention entries in bf16 = 3.6 GB per layer, per head. With 40 heads and 5 layers = 720 GB just for attention matrices. Not viable.

Summary tokens reduce this to `(5, 3024, 320)` = ~19M entries = 38 MB per layer per head. Feasible.

### Why 64 summary tokens per view?

A compromise:
- Too few (e.g., 8): can't capture scene diversity across views
- Too many (e.g., 256): approaches full attention cost
- 64: enough to encode "the car I'm generating", "the road layout", "the sky color"

### Why insertion at blocks 7, 15, 23, 31, 39?

Roughly every 8 blocks. Early blocks learn local structure; late blocks refine. Cross-view exchange mid-and-late gives the model a chance to:
- Establish per-view features first (early, no exchange)
- Align features across views (mid)
- Refine with shared info (late)

## Tests

```python
def test_exchange_shape():
    exc = CrossViewExchange(dim=128, num_summary_tokens=16, num_heads=4)
    x = torch.randn(5, 100, 128)  # B*V = 5, V=5, B=1
    out = exc(x, num_views=5)
    assert out.shape == x.shape

def test_exchange_mixes_views():
    """Output of view 0 must depend on inputs of other views."""
    exc = CrossViewExchange(dim=128, num_summary_tokens=16, num_heads=4)
    # Warm up: train one step so to_out isn't all zeros
    opt = torch.optim.SGD(exc.parameters(), lr=1.0)
    x = torch.randn(5, 100, 128)
    out = exc(x)
    loss = out.sum()
    loss.backward()
    opt.step()

    # Test mixing
    x_a = torch.randn(5, 100, 128)
    x_b = x_a.clone()
    x_b[3] = torch.randn(100, 128)  # change only view 3

    out_a = exc(x_a)
    out_b = exc(x_b)
    # View 0's output should differ because view 3's summary is different
    assert not torch.allclose(out_a[0], out_b[0], atol=1e-5)

def test_exchange_within_view_consistency():
    """If all views have identical content, exchange should produce identical output across views."""
    exc = CrossViewExchange(dim=128, num_summary_tokens=16, num_heads=4)
    single = torch.randn(1, 100, 128)
    x = single.expand(5, -1, -1).contiguous()
    out = exc(x)
    # All 5 view outputs should be identical (within numerical precision)
    for v in range(1, 5):
        assert torch.allclose(out[0], out[v], atol=1e-5)
```

## Pitfalls

1. **num_views hard-coded at 5**: if you ever change the number of target cameras, update this arg.
2. **Summary pool uses softmax over S (sequence)**: this gives each of K summary tokens a probabilistic aggregation over all sequence positions. Don't confuse with softmax over K.
3. **Memory expand**: `.expand().reshape()` creates a contiguous copy. For very large V*K, prefer `.unsqueeze().repeat()` only if needed (expand is lazy, reshape forces materialization here).
