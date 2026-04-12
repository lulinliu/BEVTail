# Module Spec: Wan Backbone

**File**: `bev_wan/models/wan_backbone.py`

## Purpose

Load the pretrained Wan2.1 14B transformer, freeze it, and expose the internal methods/attributes needed for our custom forward pass.

## Imports

We rely on `diffusers >= 0.32.0` which provides `WanTransformer3DModel`. If unavailable, fall back to loading from the official Wan2.1 repo.

```python
from diffusers import WanTransformer3DModel
# or
from wan_video.models.wan_t2v_14b import WanTransformer3DModel  # alternative
```

## Public API

```python
def load_wan_transformer(
    checkpoint_path: Path,
    dtype: torch.dtype = torch.bfloat16,
) -> WanTransformer3DModel:
    """
    Load Wan2.1 14B transformer, freeze, set to eval.

    Returns:
        wan: WanTransformer3DModel with all params frozen
    """
    wan = WanTransformer3DModel.from_pretrained(
        checkpoint_path,
        torch_dtype=dtype,
    )
    for p in wan.parameters():
        p.requires_grad = False
    wan.eval()
    return wan


def wan_block_count(wan: WanTransformer3DModel) -> int:
    """Return the number of WanBlocks. Used to compute insertion indices."""
    return len(wan.blocks)


def wan_inner_dim(wan: WanTransformer3DModel) -> int:
    return wan.config.hidden_size  # expect 5120 for 14B


def wan_patch_size(wan: WanTransformer3DModel) -> tuple[int, int, int]:
    return tuple(wan.config.patch_size)  # expect (1, 2, 2)
```

## Required Internal Hooks

The `WanBEVDecoder` needs to run the block loop manually with injections. That means we need access to:

1. `wan.patch_embedding(hidden_states, timestep, ...)` — patchify video latents + first timestep embed
2. `wan.rope_embedding(...)` — build 3D RoPE
3. `wan.condition_embedder(timestep, text_emb, ...)` — timestep + text conditioning
4. `wan.blocks` (list of `WanAttentionBlock`) — the transformer stack
5. `wan.norm_out(...)` — final LayerNorm before projection
6. `wan.proj_out(...)` — projection back to 16 patch-features
7. Unpatchify logic (may be inside `proj_out` or separate)

Inspect the actual `WanTransformer3DModel.forward` source to confirm these names. If they differ, update this spec before implementing.

## Fallback Strategy If Diffusers Doesn't Expose Internals

If the diffusers wrapper is too monolithic, subclass `WanTransformer3DModel` and reimplement its forward:

```python
class WanTransformerExposed(WanTransformer3DModel):
    """Exposes the internal block loop for our custom insertion points."""

    def forward_block_by_block(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        block_callbacks: list[Callable] | None = None,
    ) -> tuple[torch.Tensor, dict]:
        """
        Run forward pass exposing hidden states after each block.

        Args:
            block_callbacks: list of length num_blocks. For each block i,
                block_callbacks[i] is either None or a function
                (hidden_states, block_idx) -> hidden_states
                applied AFTER block i's own forward.

        Returns:
            final hidden_states after norm_out + proj_out
        """
        # Patchify
        hidden, rotary_emb = self._patchify(hidden_states)

        # Timestep + text conditioning
        time_emb = self._time_embedding(timestep)
        # ...

        # Block loop with callbacks
        for i, block in enumerate(self.blocks):
            hidden = block(
                hidden, encoder_hidden_states=text_emb,
                encoder_attention_mask=text_mask,
                timestep=time_emb, rotary_emb=rotary_emb,
            )
            if block_callbacks and block_callbacks[i] is not None:
                hidden = block_callbacks[i](hidden, i)

        # Final
        hidden = self.norm_out(hidden, time_emb)
        pred = self.proj_out(hidden)
        pred = self._unpatchify(pred, hidden_states.shape)
        return pred
```

This way `WanBEVDecoder` just provides the callbacks.

## Mock for Testing

For unit tests, provide a tiny mock that mimics the interface:

```python
class MockWanTransformer(nn.Module):
    """Tiny Wan-like model for fast tests."""

    def __init__(self, num_blocks=4, dim=128, num_heads=4, head_dim=32,
                 patch_size=(1, 2, 2), latent_channels=16):
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=dim,
            patch_size=patch_size,
            num_attention_heads=num_heads,
            attention_head_dim=head_dim,
        )
        self.patch_embedding = nn.Conv3d(
            latent_channels, dim, kernel_size=patch_size, stride=patch_size
        )
        self.blocks = nn.ModuleList([
            MockWanBlock(dim, num_heads, head_dim)
            for _ in range(num_blocks)
        ])
        self.norm_out = nn.LayerNorm(dim)
        self.proj_out = nn.Linear(dim, latent_channels * patch_size[0] * patch_size[1] * patch_size[2])

    def forward(self, x, **kwargs):
        # Minimal forward for testing
        ...


class MockWanBlock(nn.Module):
    def __init__(self, dim, num_heads, head_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x, **kwargs):
        attn_out, _ = self.attn(self.norm1(x), self.norm1(x), self.norm1(x))
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        return x
```

## Acceptance Tests

- `test_wan_backbone_load.py`: loads real Wan2.1, checks param count, all frozen
- `test_wan_backbone_forward_shape.py`: runs forward on dummy input, output shape matches input

## Pitfalls

1. **Checkpoint version mismatch**: Wan2.1 has multiple releases; verify you're loading the T2V-14B variant (not I2V or 1.3B).
2. **Flash attention dependency**: Wan2.1 may prefer flash-attn; install it explicitly.
3. **Sequence length for RoPE**: RoPE position embeddings are precomputed based on max latent dims. For 48×84 spatial + T'=3 temporal, sequence length after patching is (3 × 24 × 42) = 3024 per view. Make sure RoPE handles this.
4. **Memory at load time**: 14B in bf16 = 28 GB. Ensure GPU has at least 35 GB free before loading.
