# 06. Implementation Plan

> **Philosophy**: build bottom-up. Each phase has a strict acceptance gate. Do not move to the next phase until all tests for the current phase pass.

## Phase 0: Setup

### Tasks
1. Create `bev_wan/` package skeleton (all directories and `__init__.py` files)
2. Create `requirements_bev_wan.txt` and install dependencies
3. Download Wan2.1 14B checkpoints (`scripts/download_wan21.sh`)
4. Verify checkpoints load (tiny smoke script)
5. Create `configs/default.py` dataclasses

### Acceptance
- `python -c "import bev_wan"` succeeds
- `python -m bev_wan.scripts.verify_checkpoints` prints loaded dims without error

---

## Phase 1: Frozen Dependencies (Wan-VAE, umT5, Wan Backbone Loading)

### Tasks

#### 1.1 `models/wan_vae.py`
- Implement `WanVAEBridge` class:
  - `__init__(vae_path)`: load weights, freeze, set to eval
  - `encode(video: (N, 3, T, H, W)) -> (N, 16, T', H/8, W/8)`
  - `decode(latent: (N, 16, T', H/8, W/8)) -> (N, 3, T, H, W)`
- Handle scaling factors correctly (read from config)
- Include `[0, 1]` ↔ `[-1, 1]` conversion

#### 1.2 `models/umt5_bridge.py`
- Implement `UMT5TextEncoder`:
  - `encode(prompts: list[str]) -> (emb, mask)`
  - `null_embedding()` for CFG
- Support CPU-only mode (for precomputation)

#### 1.3 `models/wan_backbone.py`
- Implement `load_wan_transformer(path) -> WanTransformer3DModel`
- Freeze all parameters
- Expose methods we'll need: `patch_embedding(x)`, `unpatchify(x, orig_shape)`, `build_rotary_emb(shape)`, `time_embedding(t)`, `.blocks` list, `.norm_out`, `.proj_out`
- If native Wan2.1 code doesn't expose these, subclass and add them

#### 1.4 `scripts/precompute_text_emb.py`
- CLI script that loads umT5, encodes a set of prompts, saves to `text_cache/{name}.pt`

### Tests (`tests/unit/`)

- `test_wan_backbone_load.py`:
  - Loads Wan2.1 14B
  - Verifies param count matches ~14B
  - Verifies all parameters have `requires_grad = False`
  - Runs one dummy forward pass with synthetic `(1, 16, 3, 48, 84)` input and checks output shape

- `test_wan_vae_roundtrip.py`:
  - Creates dummy video `(1, 3, 8, 384, 672)` in `[0, 1]`
  - Encodes → Decodes
  - Asserts output has same shape
  - Asserts MSE between input and roundtrip is below threshold (~0.05)

- `test_umt5_encode.py`:
  - Encodes a list of 2 prompts
  - Checks output shape `(2, 256, 4096)` and mask dtype

### Acceptance Gate
- All tests pass
- Wan2.1 14B loads and forwards without errors
- Wan-VAE reconstruction loss < 0.05 MSE on a simple synthetic video

---

## Phase 2: BEV Pipeline (LSS + Backbone + Frustum Sampler + Depth Head)

### Tasks

#### 2.1 `models/lss_encoder.py`
Implements Lift-Splat-Shoot with **known** LiDAR depth (no depth distribution learning).

Key operations:
- Project camera feature pixels to 3D via depth + K⁻¹
- Transform to ego frame via extrinsics
- Splat via scatter-mean to BEV pillars

Input: `(B, 6, T', 16, H/8, W/8)` + depths + intrinsics + extrinsics
Output: `(B, T', 64, 200, 200)`

#### 2.2 `models/bev_backbone.py`
Simple ResNet-like CNN on BEV:
- Conv → BN → ReLU → Residual blocks → Conv → Output
- Input: `(B, T', 64, 200, 200)`
- Output: `(B, T', 128, 200, 200)`

#### 2.3 `models/bev_encoder.py`
Composes LSS + backbone:
- `forward(cam_features, cam_depths, cam_intrinsics, cam_extrinsics) -> (bev_features, bev_depth)`
- `bev_depth` here is just the LSS splat density (for monitoring); the **learned** depth map comes from the depth head in 2.4

#### 2.4 `models/bev_depth_head.py`
- `Conv2d(128, 1, 1)` head on BEV features
- Output: `(B, T', 1, 200, 200)`

#### 2.5 `models/frustum_sampler.py`
- Build pixel grid **spanning full image**: `u = linspace(0, W-1, 45)`, `v = linspace(0, H-1, 30)`
- For each (u, v, d) with depth_bins=[5, 15, 30, 50]: compute BEV xy
- Bilinear sample from BEV at these xy
- Attention-collapse depth bins: `(B, T', 30, 45, 4, 128) → (B, T', 1350, 128)`
- Accepts `image_size` parameter explicitly

#### 2.6 `models/bev_token_projector.py`
- `nn.Linear(128, 5120)`
- Forward: `(B, T', N, 128) -> (B, T', N, 5120)`

### Tests (`tests/unit/`)

- `test_lss_encoder.py`:
  - Synthetic 6 cameras with known depth
  - Verify output shape `(1, T', 64, 200, 200)`
  - Check that when all depths point to origin, BEV has mass concentrated at center
  - Check that LSS is deterministic given same inputs

- `test_bev_encoder.py`:
  - Full BEV encoder forward
  - Check shapes
  - Backward pass: assert gradients flow to trainable params

- `test_frustum_sampler.py`:
  - Critical: verify that a camera pointing forward has frustum samples **spanning far ahead** in ego space, not near origin
  - Verify output shape `(B, T', 1350, 128)`
  - When `bev_features` is uniform, tokens should all be similar

- `test_bev_token_projector.py`:
  - Shape test: `(1, 3, 1350, 128) → (1, 3, 1350, 5120)`

- `test_bev_depth_head.py`:
  - Shape test

### Acceptance Gate
- All unit tests pass
- BEV encoder produces reasonable-looking BEV feature maps visually (save a preview notebook)
- Frustum sampler covers the **correct** region of BEV (not just top-left)

---

## Phase 3: Decoder Conditioning Modules

### Tasks

#### 3.1 `models/perceiver_ca.py`
Perceiver-style cross-attention with `dim=5120`.

```python
class PerceiverCrossAttention(nn.Module):
    def __init__(self, dim=5120, num_heads=40, head_dim=128, cross_kv_dim=5120):
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(cross_kv_dim)
        self.to_q = nn.Linear(dim, num_heads * head_dim)
        self.to_k = nn.Linear(cross_kv_dim, num_heads * head_dim)
        self.to_v = nn.Linear(cross_kv_dim, num_heads * head_dim)
        self.to_out = nn.Linear(num_heads * head_dim, dim)

    def forward(self, hidden, bev_tokens):
        """
        hidden: (B*5, S, 5120)
        bev_tokens: (B*5, T', N, 5120)
        Returns: (B*5, S, 5120) residual
        """
        B5 = hidden.shape[0]
        kv = bev_tokens.reshape(B5, -1, bev_tokens.shape[-1])

        q = self.to_q(self.norm_q(hidden))
        k = self.to_k(self.norm_kv(kv))
        v = self.to_v(self.norm_kv(kv))

        # reshape for multi-head
        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        attn = F.scaled_dot_product_attention(q, k, v)
        attn = rearrange(attn, "b h s d -> b s (h d)")
        return self.to_out(attn)
```

#### 3.2 `models/cross_view_exchange.py`
Summary-token exchange across 5 views (see spec for details).

#### 3.3 `models/pose_mlp.py`
Simple 2-layer MLP 25 → 512 → 5120.

### Tests
- `test_perceiver_ca.py`: shape correctness, backward flow
- `test_cross_view_exchange.py`: shape correctness, view consistency
- `test_pose_mlp.py`: shape correctness

### Acceptance Gate
- All shape tests pass
- `test_perceiver_ca.py` verifies Q and KV flow independently (different grads)

---

## Phase 4: Wan-BEV Decoder (Integration)

### Tasks

#### 4.1 `models/wan_bev_decoder.py`
The orchestrator. Wraps Wan2.1 transformer + our injections.

```python
class WanBEVDecoder(nn.Module):
    def __init__(self, wan_transformer, num_perceiver=20, num_exchange=5):
        self.wan = wan_transformer
        self.perceiver_blocks = nn.ModuleList([
            PerceiverCrossAttention() for _ in range(num_perceiver)
        ])
        self.exchange_blocks = nn.ModuleList([
            CrossViewExchange() for _ in range(num_exchange)
        ])
        self.pose_mlp = PoseMLP(25, 512, 5120)

        # Determine insertion indices
        self.perceiver_at = list(range(1, 40, 2))  # every 2nd block
        self.exchange_at = [7, 15, 23, 31, 39]

    def forward(self, noisy_latents, timesteps, text_emb, text_mask,
                bev_tokens, pose_25d):
        # Embed
        hidden = self.wan.patch_embedding(noisy_latents)

        # Add pose
        pose_emb = self.pose_mlp(pose_25d)
        hidden = hidden + pose_emb.unsqueeze(1)

        # Rotary + time
        rotary = self.wan.build_rotary_emb(noisy_latents.shape)
        t_emb = self.wan.time_embedding(timesteps)

        # Block loop with injections
        p_idx = 0
        e_idx = 0
        for i, block in enumerate(self.wan.blocks):
            hidden = block(
                hidden, context=text_emb, context_mask=text_mask,
                time_emb=t_emb, rotary_emb=rotary
            )
            if i in self.perceiver_at:
                hidden = hidden + self.perceiver_blocks[p_idx](hidden, bev_tokens)
                p_idx += 1
            if i in self.exchange_at:
                hidden = hidden + self.exchange_blocks[e_idx](hidden, num_views=5)
                e_idx += 1

        # Final
        hidden = self.wan.norm_out(hidden)
        pred = self.wan.proj_out(hidden)
        pred = self.wan.unpatchify(pred, noisy_latents.shape)
        return pred
```

### Tests (`tests/integration/`)

- `test_wan_bev_decoder_forward.py`:
  - Forward pass with synthetic inputs on CPU-reduced model (use Wan2.1 1.3B for tests OR construct a tiny mock decoder)
  - Verify output shape = input shape
  - Verify gradients reach perceiver blocks, exchange blocks, pose MLP
  - Verify gradients do NOT reach Wan transformer blocks (frozen)

### Acceptance Gate
- Full decoder forward + backward on synthetic `(5, 16, 3, 48, 84)` succeeds
- No shape errors when switching between different T values
- Memory usage baseline recorded

---

## Phase 5: Dataset + Collate + Caches

### Tasks

#### 5.1 `data/lidar_bev_projection.py`
- Given UUID + timestamp, load LiDAR points, splat to BEV grid, save max-height per cell
- Output shape per UUID: `(num_frames, 1, 200, 200)`

#### 5.2 `scripts/build_lidar_bev_cache.py`
- CLI to iterate all UUIDs and build `lidar_bev_cache/{uuid}.pt`

#### 5.3 `scripts/build_camera_lidar_depth_cache.py`
- CLI to project LiDAR to each of 6 cameras, save `{uuid}/{cam}_depth.pt`
- Reuse existing `training/lidar_depth_cache.py` as inspiration

#### 5.4 `training/dataset.py`
- `SixCamBEVDataset` class
- `__getitem__` returns the dict per [02_data_contracts.md](02_data_contracts.md)
- Per-UUID random window sampling (same as vanilla TC)

#### 5.5 `training/collate.py`
- `collate_6cam_wan`: stack all tensors along new batch dim

### Tests

- `test_lidar_bev_projection.py`: synthetic LiDAR points → correct BEV cells
- `test_dataset_shapes.py`: load 1 UUID, assert all shapes match contracts
- `test_collate.py`: collate 3 samples, verify shapes

### Acceptance Gate
- Dataset can load 1 real UUID from existing data without errors
- All cache building scripts complete for at least 10 UUIDs

---

## Phase 6: Losses

### Tasks

#### 6.1 `training/losses/flow_match.py`
- Helpers for adding noise via Flow Matching
- `compute_flow_matching_loss(pred, target_velocity)`

#### 6.2 `training/losses/depth_bev.py`
- `compute_bev_depth_loss(pred, lidar_gt)` with masking over occupied cells

#### 6.3 `training/losses/view_graph.py`
- Reuse logic from existing `training/view_graph_loss.py` but applied to **decoded** views
- Include `min_overlap` threshold correctly

### Tests

- `test_flow_match_loss.py`: verify on synthetic target, gradient directions make sense
- `test_depth_bev_loss.py`: verify masking works (no grad from zero-LiDAR cells)
- `test_view_graph_loss.py`: verify small_overlap edges are skipped

### Acceptance Gate
- All loss functions produce finite gradients on synthetic inputs

---

## Phase 7: Training Loop

### Tasks

#### 7.1 `training/forward.py`
- `training_step(batch, components, scheduler, loss_weights)` per [03_training_pipeline.md](03_training_pipeline.md)

#### 7.2 `training/schedulers.py`
- Wrapper around `FlowMatchEulerDiscreteScheduler` for training (noise add)
- Expose `sigmas_for(t)` utility

#### 7.3 `training/freeze.py`
- Apply freeze policy
- `verify_freeze(components)` assertion

#### 7.4 `training/optim.py`
- Build AdamW with correct param groups
- Linear warmup schedule

#### 7.5 `training/distributed.py`
- FSDP wrapping logic
- Mixed precision config

#### 7.6 `training/checkpoint.py`
- Save: only trainable modules' state_dicts + optimizer state + step
- Load: resume from any step
- Cross-rank safety (main rank saves, all ranks barrier)

#### 7.7 `training/preview.py`
- Preview generation (calls inference pipeline)

#### 7.8 `training/train.py`
- CLI + main loop
- Parse config, build components, run loop

### Tests (`tests/integration/`)

- `test_training_step_synthetic.py`:
  - Synthetic batch (small dims, fake Wan model)
  - 3 consecutive steps
  - Verify loss decreases (or at least is finite)

- `test_training_step_real_data.py`:
  - Real dataset, 1 UUID
  - 1 step
  - Assert no NaN, no inf

- `test_checkpoint_roundtrip.py`:
  - Train 5 steps, save
  - Fresh process, load, continue 5 steps
  - Check: loss on same batch matches within floating-point tolerance

### Acceptance Gate
- All tests pass
- One full training step runs with real data on 1 GPU

---

## Phase 8: Inference

### Tasks

#### 8.1 `inference/sampler.py`
- Euler step wrapper

#### 8.2 `inference/teacher.py`
- `run_teacher_inference(components, batch, **kwargs) -> predicted_videos`
- Full denoising loop + CFG + VAE decode

#### 8.3 `inference/batch_infer.py`
- CLI for offline evaluation

### Tests

- `test_inference_teacher.py`:
  - Load trained (or smoke-trained) checkpoint
  - Run inference on 1 batch
  - Verify output shape `(B, 5, 3, T, H, W)`, range `[0, 1]`

### Acceptance Gate
- Inference produces sensible-looking videos (even if quality is low with short training)

---

## Phase 9: Smoke Training Run

### Tasks

#### 9.1 Run 100-step training on 2 UUIDs with 1 GPU
- Config: minimal smoke config
- Verify loss logs decreasing
- Verify memory fits on 1 H200
- Verify no NaN

#### 9.2 Run 1000-step training on 50 UUIDs with 4 GPUs
- Verify DDP + FSDP work
- Verify checkpoint save/resume works
- Verify preview generation succeeds

### Acceptance Gate
- Loss monotonically decreasing (with expected noise) over first 1000 steps
- Preview videos show the model starting to produce non-random output after ~1000 steps
- Memory and throughput characterized

---

## Phase 10: Scale-Up to Full Training

### Tasks

#### 10.1 8-GPU single-node run
- 5000 steps
- Validate behavior matches small-scale

#### 10.2 Full multi-node run
- 16-64 GPUs
- 40,000 steps
- Full loss schedule (warmup → ramp → full)
- Validation every 2000 steps

### Acceptance Gate
- Training completes without crashes
- Final checkpoint produces visibly reasonable 5-view outputs on eval set

---

## Dependency Graph

```
Phase 0: Setup
  ↓
Phase 1: Frozen deps (Wan-VAE, umT5, Wan backbone loading)
  ↓
Phase 2: BEV pipeline ─── parallel with ──→ Phase 3: Conditioning modules
  ↓                                           ↓
  └───────────────→ Phase 4: Decoder integration
                      ↓
                    Phase 5: Dataset + caches
                      ↓
                    Phase 6: Losses
                      ↓
                    Phase 7: Training loop
                      ↓
                    Phase 8: Inference
                      ↓
                    Phase 9: Smoke run
                      ↓
                    Phase 10: Full scale
```

Phases 2 and 3 can run in parallel. All others are sequential.

## Estimated Module Count

- 15+ model files
- 10+ training files
- 30+ test files
- 5+ scripts

Implementation by a single agent: expect 2-3 weeks of focused work to reach Phase 9; additional 1-2 weeks for Phase 10.
