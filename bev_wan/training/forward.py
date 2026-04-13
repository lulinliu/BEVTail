from __future__ import annotations

from contextlib import nullcontext

import torch
from einops import rearrange

from bev_wan.training.losses.depth_bev import compute_bev_depth_loss
from bev_wan.training.losses.flow_match import add_flow_matching_noise, compute_flow_matching_loss
from bev_wan.training.losses.view_graph import compute_view_graph_loss


def training_step(batch, components, scheduler, loss_weights):
    device = components.device
    dtype_compute = torch.bfloat16
    text_dtype = dtype_compute if device.type == "cuda" else torch.float32

    all_frames = batch["all_frames"].to(device)
    all_depths = batch["all_depths"].to(device)
    all_intrinsics = batch["all_intrinsics"].to(device)
    all_extrinsics = batch["all_extrinsics"].to(device)
    target_frames = batch["target_frames"].to(device)
    target_intrinsics = batch["target_intrinsics"].to(device)
    target_extrinsics = batch["target_extrinsics"].to(device)
    lidar_bev_gt = batch["lidar_bev_gt"].to(device)
    text_emb = batch["text_emb"].to(device=device, dtype=text_dtype)
    text_mask = batch["text_attention_mask"].to(device)

    batch_size = all_frames.shape[0]
    _, _, frames, _, height, width = all_frames.shape

    with torch.no_grad():
        all_frames_flat = rearrange(all_frames, "b n t c h w -> (b n) c t h w")
        cam_latents = components.wan_vae.encode(all_frames_flat)
        cam_latents = rearrange(
            cam_latents,
            "(b n) c t h w -> b n t c h w",
            b=batch_size,
            n=6,
        )

        target_frames_flat = rearrange(target_frames, "b n t c h w -> (b n) c t h w")
        target_latents = components.wan_vae.encode(target_frames_flat)

    autocast_context = (
        torch.autocast(device_type="cuda", dtype=dtype_compute) if device.type == "cuda" else nullcontext()
    )
    with autocast_context:
        bev_features, _ = components.bev_encoder(
            cam_features=cam_latents,
            cam_depths=all_depths,
            cam_intrinsics=all_intrinsics,
            cam_extrinsics=all_extrinsics,
        )
        bev_depth_head_out = components.bev_depth_head(bev_features)

        bev_tokens_per_view = []
        for target_index in range(target_intrinsics.shape[1]):
            tokens = components.frustum_sampler(
                bev_features=bev_features,
                cam_intrinsics=target_intrinsics[:, target_index],
                cam_extrinsics=target_extrinsics[:, target_index],
                image_size=(height, width),
            )
            bev_tokens_per_view.append(components.bev_projector(tokens))
        bev_tokens = torch.cat(bev_tokens_per_view, dim=0)

        pose_25d = torch.cat(
            [
                target_extrinsics.reshape(batch_size, 5, 16),
                target_intrinsics.reshape(batch_size, 5, 9),
            ],
            dim=-1,
        ).reshape(batch_size * 5, 25)

        sample_count = target_latents.shape[0]
        timesteps = torch.rand(sample_count, device=device, dtype=torch.float32)
        sigmas = scheduler.sigmas_for(timesteps)
        noisy_latents, _, velocity_target = add_flow_matching_noise(target_latents, sigmas)

        text_emb_expanded = text_emb.unsqueeze(1).expand(batch_size, 5, -1, -1).reshape(
            batch_size * 5,
            text_emb.shape[1],
            text_emb.shape[2],
        )
        text_mask_expanded = text_mask.unsqueeze(1).expand(batch_size, 5, -1).reshape(batch_size * 5, text_mask.shape[1])

        velocity_pred = components.wan_bev_decoder(
            noisy_latents=noisy_latents,
            timesteps=timesteps,
            text_emb=text_emb_expanded,
            text_mask=text_mask_expanded,
            bev_tokens=bev_tokens,
            pose_25d=pose_25d,
        )

    loss_rgb = compute_flow_matching_loss(velocity_pred, velocity_target)
    loss_depth = compute_bev_depth_loss(bev_depth_head_out, lidar_bev_gt, subsample_t=True)

    if float(loss_weights.get("graph", 0.0)) > 0.0:
        x0_est = noisy_latents - sigmas.view(-1, 1, 1, 1, 1) * velocity_pred
        x0_est = x0_est / (1.0 - sigmas.view(-1, 1, 1, 1, 1) + 1e-6)
        with torch.no_grad():
            decoded_rgb = components.wan_vae.decode(x0_est)
        decoded_rgb = rearrange(decoded_rgb, "(b n) c t h w -> b n t c h w", b=batch_size, n=5)
        front_gt = all_frames[:, 0:1]
        full_views = torch.cat([front_gt, decoded_rgb], dim=1)
        loss_graph = compute_view_graph_loss(
            all_views=full_views,
            cam_intrinsics=all_intrinsics,
            cam_extrinsics=all_extrinsics,
            edges=[(0, 1), (0, 2), (1, 3), (2, 4), (3, 5), (4, 5)],
            min_overlap_cells=100,
            image_size=(height, width),
        )
    else:
        loss_graph = torch.tensor(0.0, device=device)

    loss = (
        float(loss_weights.get("rgb", 1.0)) * loss_rgb
        + float(loss_weights.get("depth", 0.0)) * loss_depth
        + float(loss_weights.get("graph", 0.0)) * loss_graph
    )
    return {
        "loss": loss,
        "loss_rgb": loss_rgb.detach(),
        "loss_depth": loss_depth.detach(),
        "loss_graph": loss_graph.detach(),
    }
