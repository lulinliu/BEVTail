from __future__ import annotations

import torch
import torch.nn.functional as F


def add_flow_matching_noise(
    target_latents: torch.Tensor,
    sigmas: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    noise = torch.randn_like(target_latents)
    sigma = sigmas.view(-1, 1, 1, 1, 1)
    noisy_latents = (1.0 - sigma) * target_latents + sigma * noise
    velocity_target = noise - target_latents
    return noisy_latents, noise, velocity_target


def compute_flow_matching_loss(
    velocity_pred: torch.Tensor,
    velocity_target: torch.Tensor,
    weights: torch.Tensor | None = None,
) -> torch.Tensor:
    loss = F.mse_loss(
        velocity_pred.float(),
        velocity_target.float(),
        reduction="none",
    )
    loss = loss.mean(dim=(1, 2, 3, 4))
    if weights is not None:
        loss = loss * weights.float()
    return loss.mean()


def fm_loss_weight(sigma: torch.Tensor) -> torch.Tensor:
    return torch.ones_like(sigma)
