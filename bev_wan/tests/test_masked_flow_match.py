from __future__ import annotations

import torch

from bev_wan.training.losses.masked_flow_match import (
    add_masked_flow_matching_noise,
    compute_masked_flow_matching_loss,
    sample_per_view_timestep,
)


def test_sample_per_view_timestep_keeps_front_clean() -> None:
    steps = sample_per_view_timestep(batch_size=3, num_views=6, front_index=0, device=torch.device("cpu"))
    assert steps.shape == (3, 6)
    assert torch.allclose(steps[:, 0], torch.zeros(3))


def test_add_noise_and_masked_loss_ignore_front_view() -> None:
    z_all = torch.randn(2, 6, 4, 3, 2, 2)
    sigmas = torch.rand(2, 6)
    z_noisy, velocity_target = add_masked_flow_matching_noise(z_all, sigmas, front_index=0)

    assert torch.allclose(z_noisy[:, 0], z_all[:, 0])
    assert torch.allclose(velocity_target[:, 0], torch.zeros_like(velocity_target[:, 0]))

    velocity_pred = torch.randn_like(velocity_target, requires_grad=True)
    loss = compute_masked_flow_matching_loss(velocity_pred, velocity_target, front_index=0)
    loss.backward()

    assert velocity_pred.grad is not None
    assert torch.allclose(velocity_pred.grad[:, 0], torch.zeros_like(velocity_pred.grad[:, 0]))
