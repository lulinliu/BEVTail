from __future__ import annotations

import torch


def _forward_camera_extrinsics(device: torch.device) -> torch.Tensor:
    vehicle_to_camera = torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 1.0],
            [1.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )
    return torch.inverse(vehicle_to_camera)


def _camera_intrinsics(device: torch.device, height: int, width: int) -> torch.Tensor:
    return torch.tensor(
        [
            [6.0, 0.0, width / 2.0],
            [0.0, 6.0, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=device,
    )


def test_view_graph_loss_skips_edges_with_small_overlap(device):
    from bev_wan.training.losses.view_graph import compute_view_graph_loss

    all_views = torch.randn(1, 6, 1, 3, 12, 16, device=device, requires_grad=True)
    intrinsics = _camera_intrinsics(device, 12, 16).view(1, 1, 3, 3).expand(1, 6, 3, 3).clone()
    extrinsics = torch.eye(4, device=device).view(1, 1, 4, 4).expand(1, 6, 4, 4).clone()

    loss = compute_view_graph_loss(
        all_views=all_views,
        cam_intrinsics=intrinsics,
        cam_extrinsics=extrinsics,
        edges=[(0, 1)],
        min_overlap_cells=10_000,
        image_size=(12, 16),
    )

    assert loss.item() == 0.0
    assert not loss.requires_grad


def test_view_graph_loss_zero_for_identical_views(device):
    from bev_wan.training.losses.view_graph import compute_view_graph_loss

    base = torch.rand(1, 1, 2, 3, 12, 16, device=device)
    all_views = base.expand(1, 6, 2, 3, 12, 16).clone()
    intrinsics = _camera_intrinsics(device, 12, 16).view(1, 1, 3, 3).expand(1, 6, 3, 3).clone()
    extrinsics = _forward_camera_extrinsics(device).view(1, 1, 4, 4).expand(1, 6, 4, 4).clone()

    loss = compute_view_graph_loss(
        all_views=all_views,
        cam_intrinsics=intrinsics,
        cam_extrinsics=extrinsics,
        edges=[(0, 1)],
        min_overlap_cells=10,
        image_size=(12, 16),
    )

    assert loss.item() < 1e-6


def test_view_graph_loss_backpropagates_to_views(device):
    from bev_wan.training.losses.view_graph import compute_view_graph_loss

    all_views = torch.zeros(1, 6, 1, 3, 12, 16, device=device, requires_grad=True)
    with torch.no_grad():
        all_views[:, 1] = 1.0
    intrinsics = _camera_intrinsics(device, 12, 16).view(1, 1, 3, 3).expand(1, 6, 3, 3).clone()
    extrinsics = _forward_camera_extrinsics(device).view(1, 1, 4, 4).expand(1, 6, 4, 4).clone()

    loss = compute_view_graph_loss(
        all_views=all_views,
        cam_intrinsics=intrinsics,
        cam_extrinsics=extrinsics,
        edges=[(0, 1)],
        min_overlap_cells=10,
        image_size=(12, 16),
    )
    loss.backward()

    assert loss.item() > 0.0
    assert all_views.grad is not None
    assert torch.isfinite(all_views.grad).all()
    assert all_views.grad[:, 0].abs().sum().item() > 0.0
    assert all_views.grad[:, 1].abs().sum().item() > 0.0
