from __future__ import annotations

import torch

from bev_wan.training.schedulers import FlowMatchScheduler


def build_sigma_schedule(
    num_inference_steps: int,
    device: torch.device,
    shift: float = 5.0,
) -> torch.Tensor:
    scheduler = FlowMatchScheduler(shift=shift)
    timesteps = torch.linspace(1.0, 0.0, num_inference_steps + 1, device=device)
    return scheduler.sigmas_for(timesteps)


def euler_step(
    latents: torch.Tensor,
    velocity: torch.Tensor,
    sigma: torch.Tensor,
    sigma_next: torch.Tensor,
) -> torch.Tensor:
    delta = sigma_next - sigma
    return latents + delta.view(-1, 1, 1, 1, 1) * velocity
