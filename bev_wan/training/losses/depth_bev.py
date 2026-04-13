from __future__ import annotations

import torch


def compute_bev_depth_loss(
    depth_pred: torch.Tensor,
    depth_gt: torch.Tensor,
    subsample_t: bool = True,
) -> torch.Tensor:
    if subsample_t:
        t_prime = depth_pred.shape[1]
        gt_indices = torch.linspace(
            0,
            depth_gt.shape[1] - 1,
            t_prime,
            device=depth_gt.device,
        ).long()
        depth_gt = depth_gt[:, gt_indices]

    mask = (depth_gt > 0).float()
    diff = (depth_pred.float() - depth_gt.float()).abs()
    return (diff * mask).sum() / (mask.sum() + 1e-6)
