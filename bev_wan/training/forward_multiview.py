from __future__ import annotations

from contextlib import nullcontext

import torch
from einops import rearrange

from bev_wan.models.plucker import compute_plucker_rays, derive_cam_to_world
from bev_wan.training.losses.masked_flow_match import (
    add_masked_flow_matching_noise,
    compute_masked_flow_matching_loss,
    sample_per_view_timestep,
)


def training_step_multiview(batch, components, scheduler, loss_weights):
    device = components.device
    dtype_compute = torch.bfloat16
    text_dtype = dtype_compute if device.type == "cuda" else torch.float32

    all_frames = batch["all_frames"].to(device)
    k_pixel = batch["all_intrinsics"].to(device)
    sensor_to_vehicle = batch["all_extrinsics"].to(device)
    ego_pose = batch["ego_pose"].to(device)
    text_emb = batch["text_emb"].to(device=device, dtype=text_dtype)
    text_mask = batch["text_attention_mask"].to(device)

    batch_size, num_views, frames, _, _, _ = all_frames.shape
    assert num_views == 6

    with torch.no_grad():
        latent_views = []
        for view_index in range(num_views):
            view_frames = rearrange(all_frames[:, view_index], "b t c h w -> b c t h w")
            latent_views.append(components.wan_vae.encode(view_frames))
        z_all = torch.stack(latent_views, dim=1)

    if device.type == "cuda":
        torch.cuda.empty_cache()

    latent_frames = z_all.shape[3]
    latent_h = z_all.shape[4]
    latent_w = z_all.shape[5]
    token_h = latent_h // 2
    token_w = latent_w // 2

    frame_indices = torch.tensor(
        [min(frames - 1, 4 * index) for index in range(latent_frames)],
        device=device,
        dtype=torch.long,
    )
    ego_pose_subsampled = ego_pose.index_select(1, frame_indices)
    cam_to_world = derive_cam_to_world(sensor_to_vehicle, ego_pose_subsampled)
    plucker = compute_plucker_rays(
        k_pixel,
        cam_to_world,
        token_h,
        token_w,
        device=device,
        dtype=torch.float32,
    )

    front_index = 0
    timesteps_per_view = sample_per_view_timestep(batch_size, num_views, front_index, device)
    sigmas = scheduler.sigmas_for(timesteps_per_view.flatten()).view(batch_size, num_views)
    z_noisy, velocity_target = add_masked_flow_matching_noise(z_all, sigmas, front_index)

    autocast_context = (
        torch.autocast(device_type="cuda", dtype=dtype_compute) if device.type == "cuda" else nullcontext()
    )
    with autocast_context:
        out = components.wan_multiview_decoder(
            z_input=z_noisy.to(dtype_compute),
            per_view_timestep=timesteps_per_view,
            text_emb=text_emb,
            text_mask=text_mask,
            plucker=plucker.to(dtype_compute),
            view_ids=torch.arange(num_views, device=device),
        )

    velocity_pred = out["velocity_pred"]
    loss_flow = compute_masked_flow_matching_loss(velocity_pred, velocity_target, front_index)
    loss_vis = torch.zeros((), device=device, dtype=loss_flow.dtype)
    loss_depth = torch.zeros((), device=device, dtype=loss_flow.dtype)

    loss = (
        float(loss_weights.get("flow", 1.0)) * loss_flow
        + float(loss_weights.get("vis", 0.0)) * loss_vis
        + float(loss_weights.get("depth", 0.0)) * loss_depth
    )
    return {
        "loss": loss,
        "loss_flow": loss_flow.detach(),
        "loss_vis": loss_vis.detach(),
        "loss_depth": loss_depth.detach(),
    }
