# 03. Training Pipeline

## 1. Forward Pass (per step)

```python
def training_step(batch, components, scheduler, loss_weights):
    """
    components: namespace holding all modules
    scheduler:  FlowMatchEulerDiscreteScheduler
    """
    device = components.device
    dtype_compute = torch.bfloat16

    # ================================================================
    # STEP 1: Move batch to device and declare shapes
    # ================================================================
    B = batch["all_frames"].shape[0]
    all_frames       = batch["all_frames"].to(device)        # (B, 6, T, 3, H, W)
    all_depths       = batch["all_depths"].to(device)        # (B, 6, T, 1, H, W)
    all_intrinsics   = batch["all_intrinsics"].to(device)    # (B, 6, 3, 3)
    all_extrinsics   = batch["all_extrinsics"].to(device)    # (B, 6, 4, 4)
    target_frames    = batch["target_frames"].to(device)     # (B, 5, T, 3, H, W)
    target_intrinsics = batch["target_intrinsics"].to(device) # (B, 5, 3, 3)
    target_extrinsics = batch["target_extrinsics"].to(device) # (B, 5, 4, 4)
    lidar_bev_gt     = batch["lidar_bev_gt"].to(device)      # (B, T, 1, 200, 200)
    text_emb         = batch["text_emb"].to(device, dtype_compute)  # (B, 256, 4096)
    text_mask        = batch["text_attention_mask"].to(device)       # (B, 256)

    # ================================================================
    # STEP 2: VAE encode all 6 cameras (frozen)
    # ================================================================
    with torch.no_grad():
        # Reshape for batched VAE encode
        all_frames_flat = rearrange(all_frames, "b n t c h w -> (b n) c t h w")
        cam_latents = components.wan_vae.encode(all_frames_flat)  # ((B*6), 16, T', H/8, W/8)
        cam_latents = rearrange(
            cam_latents, "(b n) c t h w -> b n t c h w", b=B
        )  # (B, 6, T', 16, H/8, W/8)

    # ================================================================
    # STEP 3: BEV encoding (trainable)
    # ================================================================
    bev_features, bev_depth_pred = components.bev_encoder(
        cam_features=cam_latents,
        cam_depths=all_depths,
        cam_intrinsics=all_intrinsics,
        cam_extrinsics=all_extrinsics,
    )
    # bev_features: (B, T', 128, 200, 200)
    # bev_depth_pred: (B, T', 1, 200, 200)

    # Optional: BEV depth head if architectural depth head is separate
    bev_depth_head_out = components.bev_depth_head(bev_features)  # (B, T', 1, 200, 200)

    # ================================================================
    # STEP 4: Frustum sample per target view, project to Wan dim
    # ================================================================
    H, W = all_frames.shape[-2:]

    bev_tokens_per_view = []
    for v_idx in range(5):
        global_cam_idx = v_idx + 1  # target cams are 1..5

        tokens_v = components.frustum_sampler(
            bev_features=bev_features,
            cam_intrinsics=target_intrinsics[:, v_idx],
            cam_extrinsics=target_extrinsics[:, v_idx],
            image_size=(H, W),
        )  # (B, T', 1350, 128)

        tokens_v = components.bev_projector(tokens_v)  # (B, T', 1350, 5120)
        bev_tokens_per_view.append(tokens_v)

    bev_tokens = torch.cat(bev_tokens_per_view, dim=0)  # (B*5, T', 1350, 5120)

    # ================================================================
    # STEP 5: Pose embedding
    # ================================================================
    pose_25d = torch.cat([
        target_extrinsics.reshape(B, 5, 16),
        target_intrinsics.reshape(B, 5, 9),
    ], dim=-1).reshape(B * 5, 25)
    pose_emb = components.pose_mlp(pose_25d)  # (B*5, 5120)

    # ================================================================
    # STEP 6: VAE encode target frames (frozen)
    # ================================================================
    with torch.no_grad():
        target_frames_flat = rearrange(target_frames, "b n t c h w -> (b n) c t h w")
        target_latents = components.wan_vae.encode(target_frames_flat)
        # (B*5, 16, T', H/8, W/8)

    # ================================================================
    # STEP 7: Flow Matching noise
    # ================================================================
    N = target_latents.shape[0]  # B*5
    timesteps_continuous = torch.rand(N, device=device, dtype=torch.float32)
    # Map to scheduler's discrete timestep if needed
    sigmas = scheduler.sigmas_for(timesteps_continuous)  # shape-compatible

    noise = torch.randn_like(target_latents)
    # Flow Matching: x_t = (1 - sigma) * x_0 + sigma * noise
    noisy_latents = (1.0 - sigmas.view(-1, 1, 1, 1, 1)) * target_latents \
                  + sigmas.view(-1, 1, 1, 1, 1) * noise
    # Velocity target (matches Wan2.1 native loss)
    velocity_target = noise - target_latents

    # ================================================================
    # STEP 8: Prepare text_emb broadcast to (B*5, ...)
    # ================================================================
    text_emb_expanded = text_emb.unsqueeze(1).expand(B, 5, -1, -1).reshape(B * 5, -1, text_emb.shape[-1])
    text_mask_expanded = text_mask.unsqueeze(1).expand(B, 5, -1).reshape(B * 5, -1)

    # ================================================================
    # STEP 9: Decoder forward (Wan backbone + BEV conditioning)
    # ================================================================
    with torch.autocast(device_type="cuda", dtype=dtype_compute):
        velocity_pred = components.wan_bev_decoder(
            noisy_latents=noisy_latents,        # (B*5, 16, T', H/8, W/8)
            timesteps=timesteps_continuous,     # (B*5,)
            text_emb=text_emb_expanded,         # (B*5, 256, 4096)
            text_mask=text_mask_expanded,       # (B*5, 256)
            bev_tokens=bev_tokens,              # (B*5, T', 1350, 5120)
            pose_25d=pose_25d,                  # (B*5, 25)
        )
        # velocity_pred: (B*5, 16, T', H/8, W/8)

    # ================================================================
    # STEP 10: Compute losses
    # ================================================================
    loss_rgb = F.mse_loss(velocity_pred.float(), velocity_target.float())

    # BEV depth supervision
    # Align temporal: lidar_bev_gt at T, bev_depth_head_out at T'
    lidar_bev_gt_compressed = lidar_bev_gt[:, ::4, :, :, :]  # (B, T', 1, 200, 200)
    # Mask: only supervise occupied cells
    depth_mask = (lidar_bev_gt_compressed > 0).float()
    loss_depth = F.l1_loss(
        bev_depth_head_out * depth_mask,
        lidar_bev_gt_compressed * depth_mask,
        reduction="sum",
    ) / (depth_mask.sum() + 1e-6)

    # View graph loss (only if lambda > 0, expensive due to VAE decode)
    if loss_weights["graph"] > 0:
        # Decode velocity_pred back to RGB for comparison
        # Approximation: use x_0 estimate via Flow Matching inverse
        # x_0 = noisy - sigma * velocity_pred  (from x_t = (1-s) x_0 + s noise, v = noise - x_0)
        # => x_0 = (noisy - sigmas * (velocity_pred + target_latents)) / (1 - sigmas) ≈ 
        # Simpler: when t is small, velocity ≈ -x_0 + noise; use full scheduler.step
        # For training-time graph loss, we approximate decoded views:
        x0_est = noisy_latents - sigmas.view(-1, 1, 1, 1, 1) * velocity_pred
        x0_est = x0_est / (1.0 - sigmas.view(-1, 1, 1, 1, 1) + 1e-6)

        with torch.no_grad():
            decoded_rgb = components.wan_vae.decode(x0_est)  # (B*5, 3, T, H, W)

        decoded_rgb = rearrange(decoded_rgb, "(b n) c t h w -> b n t c h w", b=B)
        # Also need front GT
        front_gt = all_frames[:, 0:1]  # (B, 1, T, 3, H, W)
        full_views = torch.cat([front_gt, decoded_rgb], dim=1)  # (B, 6, T, 3, H, W)

        loss_graph = compute_view_graph_loss(
            all_views=full_views,
            cam_intrinsics=all_intrinsics,
            cam_extrinsics=all_extrinsics,
            edges=VIEW_GRAPH_EDGES,
            min_overlap=100,
        )
    else:
        loss_graph = torch.tensor(0.0, device=device)

    # ================================================================
    # STEP 11: Total loss
    # ================================================================
    loss = (
        loss_weights["rgb"]   * loss_rgb
      + loss_weights["depth"] * loss_depth
      + loss_weights["graph"] * loss_graph
    )

    return {
        "loss": loss,
        "loss_rgb": loss_rgb.detach(),
        "loss_depth": loss_depth.detach(),
        "loss_graph": loss_graph.detach(),
    }
```

## 2. Training Loop Skeleton

```python
def train(config):
    # ================================================================
    # Setup distributed
    # ================================================================
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    # ================================================================
    # Build components
    # ================================================================
    components = build_components(config, device)

    # Freeze policy
    for p in components.wan_vae.parameters():
        p.requires_grad = False
    for p in components.wan_transformer.parameters():  # the raw Wan backbone
        p.requires_grad = False
    # All others are trainable by default

    # ================================================================
    # FSDP wrap trainable parts
    # ================================================================
    # Strategy: wrap each perceiver block + each cross-view exchange as FSDP unit
    # Other small modules (BEV encoder, pose MLP) stay as single modules
    wrap_policy = partial(size_based_auto_wrap_policy, min_num_params=1e8)
    components.wan_bev_decoder = FSDP(
        components.wan_bev_decoder,
        auto_wrap_policy=wrap_policy,
        mixed_precision=MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.float32,
            buffer_dtype=torch.bfloat16,
        ),
        sharding_strategy=ShardingStrategy.FULL_SHARD,
        device_id=device,
    )

    # ================================================================
    # Gradient checkpointing
    # ================================================================
    # Apply to all WanBlocks (even though frozen, activations are big)
    from torch.utils.checkpoint import checkpoint_sequential
    components.wan_transformer.gradient_checkpointing_enable()

    # ================================================================
    # Optimizer
    # ================================================================
    trainable_params = [p for p in components.wan_bev_decoder.parameters() if p.requires_grad]
    trainable_params += list(components.bev_encoder.parameters())
    trainable_params += list(components.bev_depth_head.parameters())
    trainable_params += list(components.frustum_sampler.parameters())
    trainable_params += list(components.bev_projector.parameters())

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=config.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.1,
    )

    scheduler_lr = get_linear_warmup_schedule(optimizer, warmup_steps=500)

    # ================================================================
    # Dataset + loader
    # ================================================================
    dataset = SixCamBEVDataset(config=config.data)
    sampler = DistributedSampler(dataset, shuffle=True)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        sampler=sampler,
        num_workers=config.num_workers,
        collate_fn=collate_6cam_wan,
        pin_memory=True,
    )

    # ================================================================
    # Flow matching scheduler
    # ================================================================
    noise_scheduler = FlowMatchEulerDiscreteScheduler(
        num_train_timesteps=1000,
        shift=5.0,  # Wan2.1 default
    )

    # ================================================================
    # Resume from checkpoint
    # ================================================================
    step = 0
    if config.resume_from:
        step = load_checkpoint(config.resume_from, components, optimizer)

    # ================================================================
    # Training loop
    # ================================================================
    components.train_mode()
    while step < config.num_steps:
        sampler.set_epoch(step)
        for batch in loader:
            loss_weights = get_loss_weights(step, config.schedule)

            optimizer.zero_grad(set_to_none=True)
            loss_dict = training_step(batch, components, noise_scheduler, loss_weights)
            loss_dict["loss"].backward()

            # Grad clip
            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)

            optimizer.step()
            scheduler_lr.step()

            step += 1

            if is_main_process():
                log_step(step, loss_dict)

            if step % config.preview_every == 0 and is_main_process():
                save_preview(components, batch, step, config.output_dir)

            if step % config.save_every == 0 and is_main_process():
                save_checkpoint(components, optimizer, step, config.output_dir)

            if step >= config.num_steps:
                break

    dist.destroy_process_group()
```

## 3. Loss Schedule

```python
def get_loss_weights(step, schedule):
    """
    Phase 1 (0-3K):     RGB + depth only
    Phase 2 (3K-15K):   Add graph loss, ramp up
    Phase 3 (15K-40K):  Full losses
    """
    if step < schedule["warmup_end"]:
        return {"rgb": 1.0, "depth": 0.1, "graph": 0.0}
    elif step < schedule["ramp_end"]:
        progress = (step - schedule["warmup_end"]) / (schedule["ramp_end"] - schedule["warmup_end"])
        return {"rgb": 1.0, "depth": 0.1, "graph": 0.01 + 0.09 * progress}
    else:
        return {"rgb": 1.0, "depth": 0.1, "graph": 0.1}
```

## 4. Freeze Verification

At the start of training, assert the freeze is correct:

```python
def verify_freeze(components):
    # Should be FROZEN (all params have requires_grad=False)
    frozen_modules = [components.wan_vae, components.wan_transformer]
    for m in frozen_modules:
        for name, p in m.named_parameters():
            assert not p.requires_grad, f"Expected {name} frozen"

    # Should be TRAINABLE
    trainable_modules = [
        components.bev_encoder,
        components.bev_depth_head,
        components.frustum_sampler,
        components.bev_projector,
        components.pose_mlp,
        components.perceiver_blocks,
        components.exchange_blocks,
    ]
    for m in trainable_modules:
        has_trainable = any(p.requires_grad for p in m.parameters())
        assert has_trainable, f"Expected {type(m).__name__} trainable"

    # Report count
    n_train = sum(p.numel() for p in trainable_params if p.requires_grad)
    n_frozen = sum(p.numel() for p in all_params if not p.requires_grad)
    logger.info(f"Trainable: {n_train / 1e9:.2f}B, Frozen: {n_frozen / 1e9:.2f}B")
```

## 5. Hyperparameters

| Param | Value |
|---|---|
| batch_size (per GPU) | 1 |
| num GPUs (min) | 8 |
| global batch | 8 (with 5 views stacked → effective 40 target clips per step) |
| learning_rate | 5e-5 |
| warmup steps | 500 |
| optimizer | AdamW (β=(0.9, 0.95), wd=0.1) |
| grad_clip | 1.0 |
| num_steps | 40,000 |
| warmup_end | 3,000 |
| ramp_end | 15,000 |
| save_every | 2,000 |
| preview_every | 500 |
| clip_length T | 8 frames |
| resolution | 384×672 |
| precision | bf16 compute, fp32 optimizer |
| VAE / text encoder | bf16, frozen |

## 6. Preview Generation

```python
def save_preview(components, batch, step, output_dir):
    """
    Run one inference step, VAE decode, save a side-by-side preview video.
    """
    components.eval_mode()
    with torch.no_grad():
        # Sample one UUID from batch
        sample = {k: v[:1] for k, v in batch.items()}

        # Run full inference loop (Teacher mode)
        from bev_wan.inference.teacher import run_teacher_inference
        predicted_videos = run_teacher_inference(
            components, sample, num_inference_steps=20
        )  # (1, 5, 3, T, H, W)

        # Build side-by-side
        # Layout per target view:
        #   [ source (front) | GT target | predicted target ]
        source = sample["all_frames"][0, 0]              # (T, 3, H, W)
        for v in range(5):
            gt = sample["all_frames"][0, v + 1]           # (T, 3, H, W)
            pred = predicted_videos[0, v]                 # (3, T, H, W) note order
            pred = pred.permute(1, 0, 2, 3)                # (T, 3, H, W)
            tile = build_tile([source, gt, pred])         # (T, 3, H, W*3)
            save_video(tile, f"{output_dir}/previews/step_{step:06d}_view_{v}.mp4")

    components.train_mode()
```
