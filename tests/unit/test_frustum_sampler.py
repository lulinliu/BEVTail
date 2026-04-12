from __future__ import annotations

import torch


def test_frustum_output_shape(device):
    from bev_wan.models.frustum_sampler import FrustumSampler

    sampler = FrustumSampler(bev_channels=32, grid_h=3, grid_w=4, depth_bins=[5.0]).to(device)
    bev = torch.randn(2, 2, 32, 20, 20, device=device)
    intrinsics = torch.eye(3, device=device).expand(2, 3, 3).clone()
    extrinsics = torch.eye(4, device=device).expand(2, 4, 4).clone()

    tokens = sampler(bev, intrinsics, extrinsics, image_size=(80, 120))

    assert tokens.shape == (2, 2, 12, 32)


def test_frustum_uses_full_image_coordinates(device):
    from bev_wan.models.frustum_sampler import FrustumSampler

    sampler = FrustumSampler(
        bev_channels=8,
        grid_h=1,
        grid_w=2,
        depth_bins=[5.0],
        bev_range=50.0,
        bev_resolution=1.0,
    ).to(device)
    bev = torch.zeros(1, 1, 8, 100, 100, device=device)
    bev[0, 0, 0, 50, 98:100] = 1.0

    intrinsics = torch.tensor(
        [[[10.0, 0.0, 0.0], [0.0, 10.0, 0.0], [0.0, 0.0, 1.0]]],
        device=device,
    )
    extrinsics = torch.eye(4, device=device).unsqueeze(0)

    tokens = sampler(bev, intrinsics, extrinsics, image_size=(40, 100))

    assert tokens[0, 0, 1, 0] > 0.49
    assert tokens[0, 0, 0, 0] < 0.5


def test_frustum_uniform_bev_produces_uniform_tokens(device):
    from bev_wan.models.frustum_sampler import FrustumSampler

    sampler = FrustumSampler(bev_channels=4, grid_h=2, grid_w=3, depth_bins=[5.0, 10.0]).to(device)
    bev = torch.ones(1, 2, 4, 20, 20, device=device)
    intrinsics = torch.tensor(
        [[[100.0, 0.0, 5.0], [0.0, 100.0, 5.0], [0.0, 0.0, 1.0]]],
        device=device,
    )
    extrinsics = torch.eye(4, device=device).unsqueeze(0)

    tokens = sampler(bev, intrinsics, extrinsics, image_size=(10, 10))

    reference = tokens[:, :, :1]
    assert torch.allclose(tokens, reference.expand_as(tokens), atol=1e-4)


def test_frustum_gradient_flow(device):
    from bev_wan.models.frustum_sampler import FrustumSampler

    sampler = FrustumSampler(bev_channels=4, grid_h=2, grid_w=2, depth_bins=[5.0, 10.0]).to(device)
    bev = torch.randn(1, 1, 4, 20, 20, device=device, requires_grad=True)
    intrinsics = torch.eye(3, device=device).unsqueeze(0)
    extrinsics = torch.eye(4, device=device).unsqueeze(0)

    tokens = sampler(bev, intrinsics, extrinsics, image_size=(40, 40))
    tokens.sum().backward()

    assert bev.grad is not None
    assert any(param.grad is not None for param in sampler.depth_attention.parameters())
