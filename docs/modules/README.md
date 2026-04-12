# Module Specs Index

Each file here is the implementation spec for one logical module. Implementers should read these before writing code for that module.

## Backbone Stack (Frozen)

| File | Module | Trainable |
|---|---|---|
| [wan_backbone.md](wan_backbone.md) | Wan2.1 14B transformer loader | ❌ |
| [vae_and_text.md](vae_and_text.md) | Wan-VAE + umT5 bridges | ❌ |

## BEV Pipeline (Trainable)

| File | Module | Trainable |
|---|---|---|
| [bev_encoder.md](bev_encoder.md) | LSS Encoder + BEV Backbone | ✅ |
| [frustum_sampler.md](frustum_sampler.md) | Per-camera BEV → token grid | ✅ |
| [bev_token_projector.md](bev_token_projector.md) | 128 → 5120 linear projector | ✅ |
| [bev_depth_head.md](bev_depth_head.md) | Depth supervision head | ✅ |

## Decoder Conditioning (Trainable)

| File | Module | Trainable |
|---|---|---|
| [perceiver_ca.md](perceiver_ca.md) | BEV → hidden cross-attention | ✅ |
| [cross_view_exchange.md](cross_view_exchange.md) | Multi-view info exchange | ✅ |
| [pose_mlp.md](pose_mlp.md) | Camera pose 25 → 5120 | ✅ |

## Orchestration

| File | Module |
|---|---|
| [wan_bev_decoder.md](wan_bev_decoder.md) | Wires all conditioning into Wan backbone |

## Losses

| File | Loss |
|---|---|
| [losses.md](losses.md) | Flow Matching + BEV Depth + View Graph |

## Implementation Order Within Each Module

Each module spec includes:
1. Contract (input/output signatures)
2. Implementation skeleton (code, not pseudocode)
3. Tests (shape, gradient flow, edge cases)
4. Pitfalls (things that will break if you're not careful)

Do not move to the next module until the current one's tests pass.
