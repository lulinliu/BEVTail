from __future__ import annotations

import torch


def test_lss_basic_shape_and_zero_depth_behavior(device):
    from bev_wan.models.lss_encoder import LSSEncoder

    lss = LSSEncoder(in_channels=16, out_channels=32, bev_range=10.0, bev_resolution=1.0).to(device)

    cam_features = torch.randn(1, 6, 2, 16, 2, 2, device=device)
    depths = torch.zeros(1, 6, 8, 1, 8, 8, device=device)
    intrinsics = torch.eye(3, device=device).expand(1, 6, 3, 3).clone()
    extrinsics = torch.eye(4, device=device).expand(1, 6, 4, 4).clone()

    out = lss(cam_features, depths, intrinsics, extrinsics)

    assert out.shape == (1, 2, 32, 20, 20)
    assert torch.count_nonzero(out) == 0


def test_lss_concentrates_mass_at_center(device):
    from bev_wan.models.lss_encoder import LSSEncoder

    lss = LSSEncoder(in_channels=16, out_channels=8, bev_range=10.0, bev_resolution=1.0).to(device)
    cam_features = torch.ones(1, 6, 1, 16, 1, 1, device=device)
    depths = torch.ones(1, 6, 4, 1, 8, 8, device=device)
    intrinsics = torch.eye(3, device=device).expand(1, 6, 3, 3).clone()
    extrinsics = torch.eye(4, device=device).expand(1, 6, 4, 4).clone()

    out = lss(cam_features, depths, intrinsics, extrinsics)

    center = out[0, 0, :, 10, 10]
    assert center.abs().sum() > 0
    assert torch.allclose(out[0, 0, :, 10, 10].abs().sum(), out[0, 0].abs().sum())


def test_lss_gradient_flow(device):
    from bev_wan.models.lss_encoder import LSSEncoder

    lss = LSSEncoder(in_channels=16, out_channels=16, bev_range=10.0, bev_resolution=1.0).to(device)
    cam_features = torch.randn(1, 6, 2, 16, 2, 2, device=device)
    depths = torch.rand(1, 6, 8, 1, 8, 8, device=device) * 5.0
    intrinsics = torch.eye(3, device=device).expand(1, 6, 3, 3).clone()
    extrinsics = torch.eye(4, device=device).expand(1, 6, 4, 4).clone()

    out = lss(cam_features, depths, intrinsics, extrinsics)
    out.sum().backward()

    assert any(param.grad is not None for param in lss.parameters())
