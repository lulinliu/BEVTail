from __future__ import annotations

from contextlib import nullcontext

import torch
from einops import rearrange

from bev_wan.inference.sampler import build_sigma_schedule, euler_step


def run_teacher_inference(
    components,
    batch,
    *,
    num_inference_steps: int = 20,
    guidance_scale: float = 1.0,
) -> torch.Tensor:
    del guidance_scale
    device = components.device
    text_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    all_frames = batch["all_frames"].to(device)
    all_depths = batch["all_depths"].to(device)
    all_intrinsics = batch["all_intrinsics"].to(device)
    all_extrinsics = batch["all_extrinsics"].to(device)
    target_intrinsics = batch["target_intrinsics"].to(device)
    target_extrinsics = batch["target_extrinsics"].to(device)
    text_emb = batch["text_emb"].to(device=device, dtype=text_dtype)
    text_mask = batch["text_attention_mask"].to(device)

    batch_size = all_frames.shape[0]
    _, _, frames, _, height, width = all_frames.shape

    with torch.no_grad():
        all_frames_flat = rearrange(all_frames, "b n t c h w -> (b n) c t h w")
        cam_latents = components.wan_vae.encode(all_frames_flat)
        cam_latents = rearrange(cam_latents, "(b n) c t h w -> b n t c h w", b=batch_size, n=6)

        source_frames = all_frames[:, 0:1].expand(-1, 5, -1, -1, -1, -1)
        source_frames_flat = rearrange(source_frames, "b n t c h w -> (b n) c t h w")
        target_latent_shape = components.wan_vae.encode(source_frames_flat).shape

    bev_features, _ = components.bev_encoder(
        cam_features=cam_latents,
        cam_depths=all_depths,
        cam_intrinsics=all_intrinsics,
        cam_extrinsics=all_extrinsics,
    )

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

    text_emb_expanded = text_emb.unsqueeze(1).expand(batch_size, 5, -1, -1).reshape(
        batch_size * 5,
        text_emb.shape[1],
        text_emb.shape[2],
    )
    text_mask_expanded = text_mask.unsqueeze(1).expand(batch_size, 5, -1).reshape(batch_size * 5, text_mask.shape[1])

    latents = torch.randn(target_latent_shape, device=device)
    sigma_schedule = build_sigma_schedule(num_inference_steps, device=device)
    autocast_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if device.type == "cuda" else nullcontext()

    for step_index in range(num_inference_steps):
        sigma = sigma_schedule[step_index].expand(latents.shape[0])
        sigma_next = sigma_schedule[step_index + 1].expand(latents.shape[0])
        timesteps = torch.full((latents.shape[0],), float(step_index) / max(num_inference_steps - 1, 1), device=device)
        with autocast_context:
            velocity = components.wan_bev_decoder(
                noisy_latents=latents,
                timesteps=timesteps,
                text_emb=text_emb_expanded,
                text_mask=text_mask_expanded,
                bev_tokens=bev_tokens,
                pose_25d=pose_25d,
            )
        latents = euler_step(latents, velocity, sigma, sigma_next)

    with torch.no_grad():
        decoded = components.wan_vae.decode(latents)
    decoded = decoded.clamp(0.0, 1.0)
    decoded = rearrange(decoded, "(b n) c t h w -> b n c t h w", b=batch_size, n=5)
    return decoded
