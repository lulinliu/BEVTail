# Module Spec: Wan-BEV Decoder (Orchestrator)

**File**: `bev_wan/models/wan_bev_decoder.py`

## Purpose

The orchestrator. Runs the Wan2.1 14B transformer's block loop **manually**, inserting our trainable modules (perceiver cross-attn, cross-view exchange, pose MLP) at the right places.

## Contract

```python
class WanBEVDecoder(nn.Module):
    def __init__(
        self,
        wan_transformer,                          # Loaded Wan2.1 14B, frozen
        num_perceiver_blocks: int = 20,
        num_exchange_blocks: int = 5,
        perceiver_insert_every: int = 2,
        exchange_insert_at: tuple[int, ...] = (7, 15, 23, 31, 39),
    ): ...

    def forward(
        self,
        noisy_latents: Tensor,  # (B*5, 16, T', H/8, W/8)
        timesteps: Tensor,      # (B*5,) in [0, 1]
        text_emb: Tensor,       # (B*5, L_text, 4096)
        text_mask: Tensor,      # (B*5, L_text)
        bev_tokens: Tensor,     # (B*5, T', 1350, 5120)
        pose_25d: Tensor,       # (B*5, 25)
    ) -> Tensor:                # (B*5, 16, T', H/8, W/8) velocity prediction
```

## Implementation Skeleton

```python
import torch
import torch.nn as nn

from bev_wan.models.perceiver_ca import PerceiverCrossAttention
from bev_wan.models.cross_view_exchange import CrossViewExchange
from bev_wan.models.pose_mlp import PoseMLP


class WanBEVDecoder(nn.Module):
    def __init__(
        self,
        wan_transformer,
        num_perceiver_blocks: int = 20,
        num_exchange_blocks: int = 5,
        perceiver_insert_every: int = 2,
        exchange_insert_at: tuple[int, ...] = (7, 15, 23, 31, 39),
    ):
        super().__init__()
        self.wan = wan_transformer

        wan_dim = wan_transformer.config.hidden_size         # 5120
        wan_num_heads = wan_transformer.config.num_attention_heads
        wan_head_dim = wan_transformer.config.attention_head_dim

        # Trainable: pose MLP
        self.pose_mlp = PoseMLP(in_dim=25, hidden_dim=512, out_dim=wan_dim)

        # Trainable: perceiver cross-attention blocks
        self.perceiver_blocks = nn.ModuleList([
            PerceiverCrossAttention(
                dim=wan_dim,
                num_heads=wan_num_heads,
                head_dim=wan_head_dim,
                cross_kv_dim=wan_dim,
            )
            for _ in range(num_perceiver_blocks)
        ])

        # Trainable: cross-view exchange blocks
        self.exchange_blocks = nn.ModuleList([
            CrossViewExchange(dim=wan_dim, num_summary_tokens=64, num_heads=8)
            for _ in range(num_exchange_blocks)
        ])

        # Compute insertion indices
        total_wan_blocks = len(wan_transformer.blocks)
        # perceiver: every `perceiver_insert_every` blocks starting at block index `perceiver_insert_every - 1`
        self.perceiver_at = list(
            range(perceiver_insert_every - 1, total_wan_blocks, perceiver_insert_every)
        )[:num_perceiver_blocks]
        self.exchange_at = list(exchange_insert_at)

        assert len(self.perceiver_at) == num_perceiver_blocks, \
            f"Cannot fit {num_perceiver_blocks} perceivers every {perceiver_insert_every} blocks in {total_wan_blocks} total"
        assert all(0 <= i < total_wan_blocks for i in self.exchange_at)

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        bev_tokens: torch.Tensor,
        pose_25d: torch.Tensor,
    ) -> torch.Tensor:
        # =======================================================
        # 1. Wan native patchify + time/text embedding
        # =======================================================
        # The exact method names here depend on the Wan2.1 impl.
        # See modules/wan_backbone.md for expected interface.
        hidden, rotary_emb = self.wan.patch_embedding_with_rope(noisy_latents)
        #   hidden: (B*5, S, 5120)   where S = T' * (H/8/2) * (W/8/2) for patch (1,2,2)

        time_emb = self.wan.time_embedding(timesteps)            # (B*5, time_dim)
        # Wan blocks expect `context` = text emb; it has its own projection internally
        context = text_emb

        # =======================================================
        # 2. Add pose embedding (broadcast to all tokens)
        # =======================================================
        pose_emb = self.pose_mlp(pose_25d)                       # (B*5, 5120)
        hidden = hidden + pose_emb.unsqueeze(1)                  # broadcast over S

        # =======================================================
        # 3. Block loop with injections
        # =======================================================
        perceiver_idx = 0
        exchange_idx = 0

        for i, block in enumerate(self.wan.blocks):
            # 3a. Wan block (frozen)
            hidden = block(
                hidden_states=hidden,
                encoder_hidden_states=context,
                encoder_attention_mask=text_mask,
                timestep=time_emb,
                rotary_emb=rotary_emb,
            )

            # 3b. Perceiver cross-attn injection
            if i in self.perceiver_at:
                hidden = hidden + self.perceiver_blocks[perceiver_idx](hidden, bev_tokens)
                perceiver_idx += 1

            # 3c. Cross-view exchange injection
            if i in self.exchange_at:
                hidden = hidden + self.exchange_blocks[exchange_idx](hidden, num_views=5)
                exchange_idx += 1

        # =======================================================
        # 4. Wan native final norm + projection + unpatchify
        # =======================================================
        hidden = self.wan.norm_out(hidden, time_emb)
        pred = self.wan.proj_out(hidden)                         # (B*5, S, patch_numel * 16)
        pred = self.wan.unpatchify(pred, noisy_latents.shape)    # (B*5, 16, T', H/8, W/8)

        return pred
```

**Note on Wan internal method names**: the above uses placeholder names (`patch_embedding_with_rope`, `time_embedding`, `norm_out`, `proj_out`, `unpatchify`). The actual names depend on which Wan2.1 implementation you use (diffusers vs Wan's own repo). The first task of Phase 4 in the implementation plan is to read the actual Wan code and map these to real attribute names.

If the native Wan transformer's forward is monolithic and doesn't let you break in between blocks, **subclass `WanTransformer3DModel` and override its forward** (see modules/wan_backbone.md "Fallback Strategy").

## Trainable / Frozen Parameter Summary

After init, the breakdown is:

```python
def parameter_summary(decoder: WanBEVDecoder):
    total = 0
    trainable = 0
    for name, p in decoder.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
    return {
        "total": total,
        "trainable": trainable,
        "frozen": total - trainable,
        "train_pct": 100 * trainable / total,
    }
```

Expected at init (after applying freeze policy on `wan_transformer`):

```
total:     ~16.3 B  (14 B Wan + 2.3 B trainable additions)
trainable:  ~2.3 B  (our additions + pose MLP)
frozen:    ~14.0 B  (Wan blocks)
train_pct: ~14 %
```

## Memory Checklist

Per forward pass on H200 (141 GB), batch 1 sample × 5 views:

```
Wan weights (bf16)              26 GB  (frozen, shared)
Wan hidden states (bf16)         3 GB  (with activation checkpointing)
Wan attention intermediates      2 GB  (flash attention saves us here)
Perceiver blocks weights (bf16)  4 GB  (20 × 200 MB)
Perceiver intermediate activ    ~1 GB   (flash attention)
Exchange blocks weights          0.3 GB
Exchange intermediates          <0.1 GB
Pose MLP                        <0.1 GB
BEV tokens                       0.8 GB  (5 × 3 × 1350 × 5120 × 2 bytes)
Noisy latents                    0.04 GB
────────────────────────────
subtotal (forward)              ~37 GB
```

Add gradient + optimizer state for trainable (~9 GB params → ~27 GB AdamW states) → ~65 GB total. Fits comfortably on H200.

## Tests

See `tests/integration/test_wan_bev_decoder_forward.py`. Key tests:

1. **Shape**: forward returns same shape as noisy_latents input
2. **Gradient flow**: gradients reach all trainable modules
3. **No gradient to Wan**: frozen Wan block gradients stay None
4. **Insertion indices valid**: perceiver and exchange counts fit the Wan depth
5. **Determinism**: same input → same output (no dropout active, no randomness)

## Pitfalls

1. **Block signature mismatch**: Wan's block forward signature may have different keyword names than our assumption. Expect to spend a day reading Wan code and matching.

2. **Patch embed returns more than hidden**: Wan's patch_embed might also set up RoPE and return a tuple. Adjust unpacking.

3. **Post-block operations**: some DiT-style models apply AdaLN gates **after** each block. If Wan does this, the order is: block → AdaLN → our injection. Don't accidentally bypass AdaLN.

4. **Unpatchify shape**: unpatchify expects the pre-patch shape. Make sure you pass `noisy_latents.shape`, not the post-patchify shape.

5. **Checkpoint compatibility**: when saving this module, you only save the trainable parts. Loading must not try to restore `wan_transformer` state from your checkpoint (Wan has its own pretrained weights).
