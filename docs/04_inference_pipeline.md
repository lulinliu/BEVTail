# 04. Inference Pipeline

## 1. Teacher Mode (all 6 cameras + LiDAR available)

Used for validation during training and for evaluation on held-out UUIDs.

### 1.1 Procedure

```python
def run_teacher_inference(
    components,
    batch,
    num_inference_steps: int = 30,
    guidance_scale: float = 5.0,
    seed: int | None = None,
) -> Tensor:
    """
    Args:
        batch: dict with same keys as training batch (but target_frames unused)
        num_inference_steps: Flow Matching Euler steps
        guidance_scale: classifier-free guidance strength
    Returns:
        predicted_videos: (B, 5, 3, T, H, W) in [0, 1]
    """
    device = components.device
    dtype_compute = torch.bfloat16

    # ================================================================
    # STEP 1: Prepare inputs (same as training steps 1-5)
    # ================================================================
    B = batch["all_frames"].shape[0]
    all_frames = batch["all_frames"].to(device)
    # ... (same as training forward)

    # VAE encode sources
    with torch.no_grad():
        cam_latents = encode_all_cameras(components.wan_vae, all_frames)

    # BEV encode
    bev_features, _ = components.bev_encoder(
        cam_latents, all_depths, all_intrinsics, all_extrinsics
    )

    # Frustum sample + project
    bev_tokens = build_bev_tokens(
        components.frustum_sampler,
        components.bev_projector,
        bev_features,
        target_intrinsics,
        target_extrinsics,
        image_size=(H, W),
    )  # (B*5, T', 1350, 5120)

    # Pose
    pose_25d = build_pose_25d(target_extrinsics, target_intrinsics)  # (B*5, 25)

    # Text
    text_emb = batch["text_emb"].to(device, dtype_compute)
    text_emb_expanded = text_emb.unsqueeze(1).expand(B, 5, -1, -1).reshape(B*5, -1, text_emb.shape[-1])

    # Null text for CFG
    null_text_emb = components.text_encoder.null_embedding().to(device, dtype_compute)
    null_text_expanded = null_text_emb.expand(B*5, -1, -1)

    # ================================================================
    # STEP 2: Set up Euler sampler
    # ================================================================
    scheduler = components.noise_scheduler
    scheduler.set_timesteps(num_inference_steps, device=device)

    # ================================================================
    # STEP 3: Start from pure noise
    # ================================================================
    latent_shape = (B * 5, VAE_LATENT_CHANNELS, T_LATENT, LATENT_H, LATENT_W)
    generator = torch.Generator(device=device).manual_seed(seed) if seed else None
    latents = torch.randn(latent_shape, device=device, dtype=dtype_compute,
                          generator=generator)
    latents = latents * scheduler.init_noise_sigma

    # ================================================================
    # STEP 4: Denoising loop
    # ================================================================
    for t in tqdm(scheduler.timesteps, desc="Euler sampling"):
        # Duplicate for CFG
        latent_model_input = torch.cat([latents, latents], dim=0)  # (2*B*5, ...)
        latent_model_input = scheduler.scale_model_input(latent_model_input, t)

        # Concat conditions for CFG
        bev_tokens_dup = torch.cat([bev_tokens, bev_tokens], dim=0)
        pose_25d_dup = torch.cat([pose_25d, pose_25d], dim=0)
        text_emb_dup = torch.cat([null_text_expanded, text_emb_expanded], dim=0)

        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=dtype_compute):
            t_batch = t.expand(latent_model_input.shape[0])
            velocity_pred = components.wan_bev_decoder(
                noisy_latents=latent_model_input,
                timesteps=t_batch,
                text_emb=text_emb_dup,
                text_mask=None,  # already built into emb
                bev_tokens=bev_tokens_dup,
                pose_25d=pose_25d_dup,
            )

        # Classifier-free guidance
        v_uncond, v_cond = velocity_pred.chunk(2, dim=0)
        v = v_uncond + guidance_scale * (v_cond - v_uncond)

        # Euler step
        latents = scheduler.step(v, t, latents).prev_sample

    # ================================================================
    # STEP 5: VAE decode
    # ================================================================
    with torch.no_grad():
        videos = components.wan_vae.decode(latents)  # (B*5, 3, T, H, W)

    videos = rearrange(videos, "(b n) c t h w -> b n c t h w", b=B)
    videos = videos.clamp(0, 1)
    return videos
```

### 1.2 Inference parameters

| Parameter | Default | Notes |
|---|---|---|
| `num_inference_steps` | 30-50 | Flow Matching converges faster than DDIM |
| `guidance_scale` | 5.0 | CFG on text; BEV is deterministic, no CFG on it |
| `seed` | None | Fixed for reproducible previews |
| sampler | `FlowMatchEulerDiscreteScheduler` | Matches Wan2.1 training |
| VAE chunk | 1 frame at a time for decode | Memory-safe |

## 2. Student Mode (v2 — out of scope for initial implementation)

Used when only the front camera + monocular depth + ego pose estimate is available at deployment.

### 2.1 Architecture change vs Teacher

The only difference is how `bev_features` is produced:

```
Teacher:
  6 cam RGB → VAE → 6 cam features → LSS (with 6 LiDAR depths) → BEV

Student:
  1 cam RGB (front) → VAE → 1 cam features
  1 cam RGB → DepthCrafter → 1 cam depth
  → partial LSS (only front camera contributes) → partial BEV
  → [BEV Completion Network (NEW)] → full BEV
```

### 2.2 BEV Completion Network

A separate model trained to complete partial BEV into full BEV, using the training-time BEV as GT.

```python
class BEVCompletionNet(nn.Module):
    def __init__(self, in_channels=128, out_channels=128):
        self.encoder = Unet2D(in_channels, 256)
        self.decoder = Unet2D(256, out_channels)
    
    def forward(self, partial_bev, ego_pose):
        # partial_bev: (B, T', 128, 200, 200) with many zero cells
        # ego_pose: (B, T, 6) or similar
        ...
        return full_bev  # (B, T', 128, 200, 200)
```

### 2.3 Training BEV Completion

Optional auxiliary loss during main training:

1. Run LSS on all 6 cameras → `bev_full`
2. Run LSS on only front camera → `bev_partial`
3. `completion_pred = bev_completion_net(bev_partial, ego_pose)`
4. `L_completion = L1(completion_pred, bev_full.detach())`

Adds to total loss with weight ~0.05. Can be deferred until after Teacher mode is validated.

## 3. Batch-Time Inference (offline evaluation)

For processing many UUIDs offline:

```python
@torch.no_grad()
def batch_inference(components, dataset, output_dir, batch_size=1):
    loader = DataLoader(dataset, batch_size=batch_size,
                        collate_fn=collate_6cam_wan, shuffle=False)

    for batch in tqdm(loader):
        predictions = run_teacher_inference(components, batch, num_inference_steps=50)
        # (B, 5, 3, T, H, W)

        for b in range(batch["all_frames"].shape[0]):
            uuid = batch["uuid"][b]
            for v in range(5):
                cam_name = CAMERA_NAMES[v + 1]
                vid = predictions[b, v]  # (3, T, H, W)
                save_video(vid, output_dir / uuid / f"{cam_name}_pred.mp4", fps=30)
```

## 4. Memory Optimization for Inference

Inference is less memory-hungry than training (no backward), but the 14B backbone is still large. Recommendations:

1. **VAE decode chunked**: decode one temporal slice at a time
2. **Text encoder offloaded**: already precomputed, just load embeddings
3. **bf16 throughout**: no fp32 needed for inference
4. **CFG batching**: run cond + uncond in one batch (2x memory during denoising, but skipping it doubles latency)
5. **KV cache**: if we add autoregressive inference later; not needed for parallel denoising

With these, Teacher-mode inference fits on a single H200 80GB for batch_size=1.

## 5. Output Format

```
output_dir/
└── {uuid}/
    ├── front_left_pred.mp4       # 5 generated target view videos
    ├── front_right_pred.mp4
    ├── rear_left_pred.mp4
    ├── rear_right_pred.mp4
    ├── rear_pred.mp4
    ├── preview_tile.mp4           # 2x3 grid: source + 5 predictions
    └── metadata.json              # inference config, timing, seed
```

## 6. Validation Metrics

At inference time, compute and log:

1. **Pixel metrics** (per view):
   - PSNR, SSIM, LPIPS vs GT target frames (when available)

2. **Temporal consistency** (per view):
   - Flow-based warping error between consecutive frames

3. **Cross-view consistency** (across views):
   - L1 over BEV-overlap correspondences (same as `L_graph` but on final decoded outputs)

4. **Inference speed**:
   - Wall time per sample, per 8-frame clip

Report per-view and averaged across the 5 target views.
