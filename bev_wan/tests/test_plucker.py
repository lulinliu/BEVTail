from __future__ import annotations

import math

import torch

from bev_wan.models.plucker import compute_plucker_rays, derive_cam_to_world


def _rot_y(theta_deg: float) -> torch.Tensor:
    theta = math.radians(theta_deg)
    return torch.tensor(
        [
            [math.cos(theta), 0.0, math.sin(theta)],
            [0.0, 1.0, 0.0],
            [-math.sin(theta), 0.0, math.cos(theta)],
        ],
        dtype=torch.float32,
    )


def test_compute_plucker_rays_for_orthogonal_cameras() -> None:
    k = torch.tensor(
        [[[[16.0, 0.0, 8.0], [0.0, 16.0, 8.0], [0.0, 0.0, 1.0]]] * 2],
        dtype=torch.float32,
    )
    sensor_to_vehicle = torch.eye(4, dtype=torch.float32).view(1, 1, 4, 4).repeat(1, 2, 1, 1)
    sensor_to_vehicle[0, 1, :3, :3] = _rot_y(90.0)

    cam_to_world = derive_cam_to_world(sensor_to_vehicle, ego_pose=None)
    plucker = compute_plucker_rays(k, cam_to_world, height=1, width=1, device=torch.device("cpu"))

    assert plucker.shape == (1, 2, 1, 6, 1, 1)
    dirs = plucker[0, :, 0, :3, 0, 0]
    moments = plucker[0, :, 0, 3:, 0, 0]

    assert torch.allclose(dirs.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(moments, torch.zeros_like(moments), atol=1e-6)
    assert torch.allclose(torch.dot(dirs[0], dirs[1]), torch.zeros(()), atol=1e-5)
