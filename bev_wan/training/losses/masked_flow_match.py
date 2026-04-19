from __future__ import annotations

import torch


def sample_per_view_timestep(
    batch_size: int,
    num_views: int,
    front_index: int,
    device: torch.device,
) -> torch.Tensor:
    timesteps = torch.rand(batch_size, num_views, device=device, dtype=torch.float32)
    timesteps[:, front_index] = 0.0
    return timesteps


def add_masked_flow_matching_noise(
    z_all: torch.Tensor,
    sigmas: torch.Tensor,
    front_index: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    if z_all.ndim != 6:
        raise ValueError(f"z_all must have shape (B, V, C, T, H, W), got {tuple(z_all.shape)}")
    if sigmas.shape != z_all.shape[:2]:
        raise ValueError(f"sigmas must have shape (B, V), got {tuple(sigmas.shape)}")

    noise = torch.randn_like(z_all)
    sigma = sigmas[:, :, None, None, None, None].to(device=z_all.device, dtype=z_all.dtype)
    z_noisy = (1.0 - sigma) * z_all + sigma * noise
    velocity_target = noise - z_all

    z_noisy = z_noisy.clone()
    velocity_target = velocity_target.clone()
    z_noisy[:, front_index] = z_all[:, front_index]
    velocity_target[:, front_index] = 0
    return z_noisy, velocity_target


def compute_masked_flow_matching_loss(
    velocity_pred: torch.Tensor,
    velocity_target: torch.Tensor,
    front_index: int,
) -> torch.Tensor:
    if velocity_pred.shape != velocity_target.shape:
        raise ValueError("velocity_pred and velocity_target must have the same shape")
    view_mask = torch.ones(velocity_pred.shape[1], device=velocity_pred.device, dtype=torch.bool)
    view_mask[front_index] = False
    if not torch.any(view_mask):
        raise ValueError("at least one target view is required")
    diff = velocity_pred[:, view_mask] - velocity_target[:, view_mask]
    return diff.float().pow(2).mean()
