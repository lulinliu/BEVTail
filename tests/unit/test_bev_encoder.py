from __future__ import annotations

import torch


def test_bev_encoder_shape_and_backward(device):
    from bev_wan.models.bev_encoder import BEVEncoder

    encoder = BEVEncoder(
        in_channels=16,
        lss_channels=32,
        backbone_channels=64,
        bev_range=10.0,
        bev_resolution=1.0,
    ).to(device)

    cam_features = torch.randn(1, 6, 2, 16, 2, 2, device=device)
    depths = torch.rand(1, 6, 8, 1, 8, 8, device=device) * 5.0
    intrinsics = torch.eye(3, device=device).expand(1, 6, 3, 3).clone()
    extrinsics = torch.eye(4, device=device).expand(1, 6, 4, 4).clone()

    bev, bev_depth = encoder(cam_features, depths, intrinsics, extrinsics)

    assert bev.shape == (1, 2, 64, 20, 20)
    assert bev_depth.shape == (1, 2, 1, 20, 20)

    loss = bev.mean() + bev_depth.mean()
    loss.backward()

    assert any(param.grad is not None for param in encoder.parameters())
