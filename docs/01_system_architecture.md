# 01. System Architecture

## 1. Full Data Flow (Training Time)

```
═══════════════════════════════════════════════════════════════════════════
  RAW INPUT                                                  DATASET OUTPUT
═══════════════════════════════════════════════════════════════════════════

  per-UUID directory                       SixCamBEVDataset.__getitem__(idx)
  └── camera/*/{uuid}.*.mp4                 ↓
  └── camera/*/timestamps.parquet           batch = {
  └── calibration/*.parquet                   "all_frames":      (6, T, 3, H, W),
  └── lidar/*.parquet                         "all_depths":      (6, T, 1, H, W),
                                              "all_intrinsics":  (6, 3, 3),
                                              "all_extrinsics":  (6, 4, 4),
                                              "source_frames":   (1, T, 3, H, W),
                                              "target_frames":   (5, T, 3, H, W),
                                              "target_intrinsics": (5, 3, 3),
                                              "target_extrinsics": (5, 4, 4),
                                              "lidar_bev_gt":    (T, 1, 200, 200),
                                            }

═══════════════════════════════════════════════════════════════════════════
  ENCODER STACK                                          SHARED WORLD STATE
═══════════════════════════════════════════════════════════════════════════

  all_frames (B, 6, T, 3, H, W)
          │
          ▼
  ┌─────────────────────────────┐
  │ [FROZEN] Wan-VAE.encode     │
  │   reshape to (B*6, 3, T, H, W)
  │   → latents (B*6, 16, T', H/8, W/8)
  │                             │
  │   T' = ceil(T/4) + 1        │
  │   (causal temporal compression) │
  └──────────────┬──────────────┘
                 │
                 ▼
   cam_features (B, 6, T', 16, H/8, W/8)
                 │
                 ├─────────────────────┬────────────────────┐
                 │                     │                    │
                 ▼                     ▼                    ▼
  ┌──────────────────────┐  ┌───────────────────┐  ┌────────────────┐
  │ [TRAIN] LSS Encoder  │  │ depth resample    │  │  pass through  │
  │                      │  │  (B, 6, T, 1, ...)│  │                │
  │ proj:  16 → 64       │  │  → (B, 6, T', 1,  │  │                │
  │ lift to 3D:          │  │      H/8, W/8)    │  │                │
  │   depth-weighted     │  └────────┬──────────┘  └────────────────┘
  │   backproject        │           │
  │ splat to BEV:        │           │
  │   (B, T', 64, 200, 200)
  └──────────┬───────────┘           │
             │                       │
             ▼                       │
  ┌──────────────────────┐           │
  │ [TRAIN] BEV Backbone │           │
  │   ResNet-like CNN    │           │
  │   (B, T', 64, 200, 200)
  │   → (B, T', 128, 200, 200)       │
  │   = world state z_t              │
  └──────────┬───────────┘           │
             │                       │
             ├───────────────────────┤
             │                       │
             │                       ▼
             │              ┌────────────────────┐
             │              │ [TRAIN] Depth Head │
             │              │   Conv2d(128, 1, 1)│
             │              │   → (B, T', 1, 200, 200)
             │              │                    │
             │              │   L_depth vs       │
             │              │   lidar_bev_gt     │
             │              └────────────────────┘
             ▼
 (continues below)

═══════════════════════════════════════════════════════════════════════════
  FRUSTUM SAMPLING PER VIEW                                        TOKENIZATION
═══════════════════════════════════════════════════════════════════════════

  bev_features (B, T', 128, 200, 200)
             │
             ▼
  for v in [1, 2, 3, 4, 5]:  # 5 target views
             │
             ▼
  ┌──────────────────────────────────────┐
  │ [TRAIN] Frustum Sampler (per camera) │
  │                                      │
  │   grid of sample points:             │
  │     (u, v) over FULL target image    │
  │     (u, v) in [0, W) × [0, H)        │
  │     depth bins: [5m, 15m, 30m, 50m]  │
  │                                      │
  │   for each (u, v, d):                │
  │     P_cam = K_v^-1 @ [u, v, 1] * d   │
  │     P_ego = E_v @ P_cam              │
  │     bev_xy = (P_ego.xy + 50) / 0.5   │
  │                                      │
  │   bilinear_sample(bev, bev_xy)       │
  │   collapse depth via attention       │
  │   → (B, T', 1350, 128)               │
  └──────────┬───────────────────────────┘
             │
             ▼
  ┌──────────────────────────────────────┐
  │ [TRAIN] BEV Token Projector          │
  │   nn.Linear(128, 5120)               │
  │   → (B, T', 1350, 5120)              │
  └──────────┬───────────────────────────┘
             │
  stack 5 views along batch dim:
             │
             ▼
  bev_tokens (B*5, T', 1350, 5120)

═══════════════════════════════════════════════════════════════════════════
  NOISE + DECODER                                                    GENERATE
═══════════════════════════════════════════════════════════════════════════

  target_frames (B, 5, T, 3, H, W)
             │
             ▼
  ┌─────────────────────────────┐
  │ [FROZEN] Wan-VAE.encode     │
  │   reshape to (B*5, 3, T, H, W)
  │   → (B*5, 16, T', H/8, W/8) │
  └──────────────┬──────────────┘
                 │
  target_latents │ (B*5, 16, T', H/8, W/8)
                 │
                 ▼
  ┌─────────────────────────────┐
  │ Flow Matching noise         │
  │   t ~ Uniform[0, 1]          │
  │   noise ~ N(0, I)            │
  │   noisy = (1-t)*target + t*noise
  │   velocity_target = noise - target
  └──────────────┬──────────────┘
                 │
                 │     text prompt (precomputed umT5 emb)
                 │     pose_25d (5 views)    lidar_bev_gt...
                 │          │                        │
                 ▼          ▼                        │
  ┌─────────────────────────────────────────┐       │
  │ [TRAIN] Pose MLP                        │       │
  │   (B*5, 25) → (B*5, 5120)               │       │
  └──────────────┬──────────────────────────┘       │
                 │                                  │
                 ▼                                  │
  ┌─────────────────────────────────────────────────┴──┐
  │ Wan2.1 14B Decoder (with BEV conditioning)         │
  │                                                    │
  │  Input:                                            │
  │    hidden_states = noisy_latents                   │
  │                    (B*5, 16, T', H/8, W/8)         │
  │    context       = text_embeds  (B*5, L_text, D_text)
  │    bev_tokens    = (B*5, T', 1350, 5120)           │
  │    pose_emb      = (B*5, 5120)                     │
  │    timestep      = t                               │
  │                                                    │
  │  Layer stack (40 Wan blocks total):                │
  │    ┌──────────────────────────────────────────┐    │
  │    │ Wan Patch Embed: 16 → 5120 tokens        │    │
  │    │ Add pose_emb broadcast to all tokens      │    │
  │    └──────────────────────────────────────────┘    │
  │                                                    │
  │    for block_idx in range(40):                    │
  │      ┌──────────────────────────────────────┐      │
  │      │ [FROZEN] WanBlock                    │      │
  │      │   self-attn + text-cross-attn + FFN  │      │
  │      └──────────────────────────────────────┘      │
  │      if (block_idx + 1) % 2 == 0:                  │
  │        ┌────────────────────────────────────┐      │
  │        │ [TRAIN] Perceiver Cross-Attn       │      │
  │        │   Q = hidden, KV = bev_tokens      │      │
  │        └────────────────────────────────────┘      │
  │      if (block_idx + 1) in {8, 16, 24, 32, 40}:    │
  │        ┌────────────────────────────────────┐      │
  │        │ [TRAIN] Cross-View Exchange        │      │
  │        │   share info across 5 views        │      │
  │        └────────────────────────────────────┘      │
  │                                                    │
  │  ┌──────────────────────────────────────────┐      │
  │  │ Wan final norm + proj: 5120 → 16         │      │
  │  └──────────────────────────────────────────┘      │
  │                                                    │
  │  Output: velocity_pred (B*5, 16, T', H/8, W/8)     │
  └───────────────────────────┬────────────────────────┘
                              │
                              │
═══════════════════════════════════════════════════════════════════════════
  LOSSES                                                       TRAINING SIGNAL
═══════════════════════════════════════════════════════════════════════════

                              │
                              ▼
  ┌──────────────────────────────────────────────────┐
  │  L_rgb = MSE(velocity_pred, velocity_target)     │
  │                                                  │
  │  L_depth = L1(bev_depth_pred, lidar_bev_gt)      │
  │                                                  │
  │  (optional, late training)                       │
  │  L_graph = view_graph_l1(decoded_views, edges)   │
  │    requires VAE.decode(velocity_pred) → RGB      │
  │                                                  │
  │  L = 1.0*L_rgb + 0.1*L_depth + λ*L_graph         │
  └──────────────────────────────────────────────────┘

═══════════════════════════════════════════════════════════════════════════
```

## 2. Component Summary

| # | Component | Trainable? | Lives In | Purpose |
|---|---|---|---|---|
| 1 | Wan-VAE (encode + decode) | FROZEN | `bev_wan/models/wan_vae.py` | 3D video ↔ latent |
| 2 | umT5 text encoder | FROZEN (precompute) | `bev_wan/models/umt5_bridge.py` | Text → embeddings |
| 3 | Wan2.1 14B transformer | FROZEN | `bev_wan/models/wan_backbone.py` | 40 WanBlocks, video prior |
| 4 | LSS Encoder | TRAIN | `bev_wan/models/lss_encoder.py` | Lift cam features to BEV |
| 5 | BEV Backbone | TRAIN | `bev_wan/models/bev_backbone.py` | Refine BEV grid |
| 6 | Frustum Sampler | TRAIN | `bev_wan/models/frustum_sampler.py` | BEV → per-cam tokens |
| 7 | BEV Token Projector | TRAIN | `bev_wan/models/bev_token_projector.py` | 128 → 5120 linear |
| 8 | Pose MLP | TRAIN | `bev_wan/models/pose_mlp.py` | 25 → 5120 |
| 9 | Perceiver Cross-Attention × 20 | TRAIN | `bev_wan/models/perceiver_ca.py` | Inject BEV into decoder |
| 10 | Cross-View Exchange × 5 | TRAIN | `bev_wan/models/cross_view_exchange.py` | Share info across 5 views |
| 11 | BEV Depth Head | TRAIN | `bev_wan/models/bev_depth_head.py` | BEV → depth map |
| 12 | Flow Matching scheduler | N/A | `bev_wan/training/schedulers.py` | Noise add/step |

## 3. Parameter Count

| Component | Params (approx) | Status |
|---|---|---|
| Wan2.1 14B transformer | ~14.0 B | FROZEN |
| Wan-VAE | ~0.4 B | FROZEN |
| umT5-XXL | ~11.0 B | FROZEN (CPU / precomputed) |
| LSS Encoder | ~1 M | TRAIN |
| BEV Backbone | ~5 M | TRAIN |
| Frustum Sampler (attention collapse) | ~2 M | TRAIN |
| BEV Token Projector | ~0.7 M | TRAIN |
| Pose MLP | ~13 M | TRAIN |
| Perceiver CA × 20 (dim=5120) | ~2.1 B | TRAIN |
| Cross-View Exchange × 5 (dim=5120) | ~150 M | TRAIN |
| BEV Depth Head | ~0.1 M | TRAIN |
| **Total trainable** | **~2.3 B** | |

## 4. Backbone Hook Strategy

Wan2.1's `WanTransformer3DModel.forward` runs a `for block in self.blocks:` loop. We need to intercept between blocks.

**Strategy**: Subclass or wrap. We define `WanBEVDecoder` which holds:

1. A reference to the frozen `WanTransformer3DModel`
2. A `nn.ModuleList` of `PerceiverCrossAttention` blocks (20 of them)
3. A `nn.ModuleList` of `CrossViewExchange` blocks (5 of them)
4. A `PoseMLP` module

Its forward re-implements the block loop but inserts our modules at fixed indices:

```python
class WanBEVDecoder(nn.Module):
    def __init__(self, wan_transformer, perceiver_blocks, exchange_blocks, pose_mlp):
        super().__init__()
        self.wan = wan_transformer  # frozen
        self.perceiver_blocks = perceiver_blocks  # 20 trainable
        self.exchange_blocks = exchange_blocks    # 5 trainable
        self.pose_mlp = pose_mlp                   # trainable

        self.perceiver_insert_at = [1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
                                    21, 23, 25, 27, 29, 31, 33, 35, 37, 39]
        self.exchange_insert_at = [7, 15, 23, 31, 39]

    def forward(self, noisy_latents, timestep, context, bev_tokens, pose_25d):
        # 1. Patch embed through Wan's native patch embed
        hidden = self.wan.patch_embedding(noisy_latents)  # (B*5, S, 5120)

        # 2. Add pose embedding (broadcast to all tokens)
        pose_emb = self.pose_mlp(pose_25d)  # (B*5, 5120)
        hidden = hidden + pose_emb.unsqueeze(1)

        # 3. Compute timestep + rotary embeddings via Wan's native utilities
        time_emb = self.wan.time_embedding(timestep)
        rotary_emb = self.wan.build_rotary_emb(noisy_latents.shape)

        # 4. Block loop with insertions
        perceiver_idx = 0
        exchange_idx = 0
        for i, block in enumerate(self.wan.blocks):
            hidden = block(hidden, context=context,
                           time_emb=time_emb, rotary_emb=rotary_emb)

            if i in self.perceiver_insert_at:
                hidden = hidden + self.perceiver_blocks[perceiver_idx](
                    hidden, bev_tokens
                )
                perceiver_idx += 1

            if i in self.exchange_insert_at:
                hidden = hidden + self.exchange_blocks[exchange_idx](
                    hidden, num_views=5
                )
                exchange_idx += 1

        # 5. Final norm + project back to 16 latent channels
        hidden = self.wan.norm_out(hidden)
        velocity_pred = self.wan.proj_out(hidden)

        # 6. Unpatchify back to (B*5, 16, T', H/8, W/8)
        velocity_pred = self.wan.unpatchify(velocity_pred, noisy_latents.shape)
        return velocity_pred
```

**Note**: exact method names (`patch_embedding`, `time_embedding`, `unpatchify`) depend on the specific Wan2.1 implementation we integrate. See [modules/wan_backbone.md](modules/wan_backbone.md) for library-specific guidance.

## 5. What Changes Between Training and Inference

| Aspect | Training | Inference (Teacher) | Inference (Student) |
|---|---|---|---|
| `all_frames` source | Real GT | Real GT | Only front from real, others = ? |
| Target frames | Real GT (for supervision) | N/A (we predict them) | N/A |
| LiDAR depth | Real GT | N/A | N/A (monocular depth instead) |
| Noise schedule | `t ~ Uniform` sample | `scheduler.set_timesteps(N=50)` | same |
| Forward pass | 1 step | Iterate N times | Iterate N times |
| VAE decode | Only for preview | Always (final output) | Always |
| Losses | All computed | None | None |

Student mode additionally requires a **BEV completion network** that fills in the missing camera features — this is out of scope for v1.
