from __future__ import annotations

import torch


def test_add_flow_matching_noise_matches_sigma_endpoints(device):
    from bev_wan.training.losses.flow_match import add_flow_matching_noise

    target = torch.randn(2, 16, 3, 4, 5, device=device)
    sigmas = torch.tensor([0.0, 1.0], device=device)

    noisy, noise, velocity = add_flow_matching_noise(target, sigmas)

    assert torch.allclose(noisy[0], target[0])
    assert torch.allclose(noisy[1], noise[1])
    assert torch.allclose(velocity, noise - target)


def test_flow_match_loss_zero_at_perfect_prediction(device):
    from bev_wan.training.losses.flow_match import compute_flow_matching_loss

    target = torch.randn(5, 16, 3, 8, 10, device=device)
    pred = target.clone()

    loss = compute_flow_matching_loss(pred, target)

    assert loss.item() < 1e-6


def test_flow_match_loss_finite_gradient(device):
    from bev_wan.training.losses.flow_match import compute_flow_matching_loss

    pred = torch.randn(5, 16, 3, 8, 10, device=device, requires_grad=True)
    target = torch.randn(5, 16, 3, 8, 10, device=device)

    loss = compute_flow_matching_loss(pred, target)
    loss.backward()

    assert pred.grad is not None
    assert torch.isfinite(pred.grad).all()
