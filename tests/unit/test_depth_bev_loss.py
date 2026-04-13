from __future__ import annotations

import torch


def test_depth_bev_loss_zero_when_prediction_matches_gt(device):
    from bev_wan.training.losses.depth_bev import compute_bev_depth_loss

    gt = torch.zeros(1, 3, 1, 6, 6, device=device)
    gt[:, :, :, 2, 3] = 4.0
    pred = gt.clone()

    loss = compute_bev_depth_loss(pred, gt, subsample_t=False)

    assert loss.item() < 1e-6


def test_depth_bev_loss_masks_zero_lidar_cells(device):
    from bev_wan.training.losses.depth_bev import compute_bev_depth_loss

    gt = torch.zeros(1, 3, 1, 6, 6, device=device)
    gt[:, :, :, 1, 1] = 2.0
    pred = torch.zeros_like(gt, requires_grad=True)
    with torch.no_grad():
        pred[:, :, :, 4, 4] = 100.0

    loss = compute_bev_depth_loss(pred, gt, subsample_t=False)
    loss.backward()

    assert pred.grad is not None
    assert pred.grad[:, :, :, 4, 4].abs().sum().item() == 0.0
    assert pred.grad[:, :, :, 1, 1].abs().sum().item() > 0.0


def test_depth_bev_loss_temporal_subsample_aligns_to_prediction(device):
    from bev_wan.training.losses.depth_bev import compute_bev_depth_loss

    gt = torch.zeros(1, 8, 1, 4, 4, device=device)
    gt[:, 0, :, 0, 0] = 1.0
    gt[:, 3, :, 1, 1] = 2.0
    gt[:, 7, :, 2, 2] = 3.0
    pred = torch.zeros(1, 3, 1, 4, 4, device=device)
    pred[:, 0, :, 0, 0] = 1.0
    pred[:, 1, :, 1, 1] = 2.0
    pred[:, 2, :, 2, 2] = 3.0

    loss = compute_bev_depth_loss(pred, gt, subsample_t=True)

    assert loss.item() < 1e-6
