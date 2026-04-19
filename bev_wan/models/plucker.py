from __future__ import annotations

import torch
import torch.nn.functional as F


TOKEN_DOWNSAMPLE = 16.0


def derive_cam_to_world(
    sensor_to_vehicle: torch.Tensor,
    ego_pose: torch.Tensor | None,
) -> torch.Tensor:
    """Compose sensor-to-vehicle with vehicle-to-world poses."""
    if sensor_to_vehicle.ndim != 4 or sensor_to_vehicle.shape[-2:] != (4, 4):
        raise ValueError(
            "sensor_to_vehicle must have shape (B, V, 4, 4), "
            f"got {tuple(sensor_to_vehicle.shape)}",
        )

    batch, views = sensor_to_vehicle.shape[:2]
    if ego_pose is None:
        return sensor_to_vehicle.unsqueeze(2)

    if ego_pose.ndim != 4 or ego_pose.shape[-2:] != (4, 4):
        raise ValueError(f"ego_pose must have shape (B, T, 4, 4), got {tuple(ego_pose.shape)}")
    if ego_pose.shape[0] != batch:
        raise ValueError("sensor_to_vehicle and ego_pose batch dims must match")

    return torch.matmul(
        ego_pose[:, None, :, :, :],
        sensor_to_vehicle[:, :, None, :, :],
    )


def compute_plucker_rays(
    K: torch.Tensor,
    E_cam_to_world: torch.Tensor,
    height: int,
    width: int,
    device: torch.device,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Compute token-grid Plucker rays in world coordinates."""
    if K.ndim != 4 or K.shape[-2:] != (3, 3):
        raise ValueError(f"K must have shape (B, V, 3, 3), got {tuple(K.shape)}")
    if E_cam_to_world.ndim != 5 or E_cam_to_world.shape[-2:] != (4, 4):
        raise ValueError(
            "E_cam_to_world must have shape (B, V, T, 4, 4), "
            f"got {tuple(E_cam_to_world.shape)}",
        )
    if K.shape[:2] != E_cam_to_world.shape[:2]:
        raise ValueError("K and E_cam_to_world batch/view dims must match")

    K = K.to(device=device, dtype=dtype)
    E_cam_to_world = E_cam_to_world.to(device=device, dtype=dtype)

    K_token = K.clone()
    K_token[..., 0, :] /= TOKEN_DOWNSAMPLE
    K_token[..., 1, :] /= TOKEN_DOWNSAMPLE
    inv_k = torch.linalg.inv(K_token)

    grid_y, grid_x = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    pixels = torch.stack(
        [
            grid_x + 0.5,
            grid_y + 0.5,
            torch.ones_like(grid_x),
        ],
        dim=-1,
    ).reshape(-1, 3)

    dirs_cam = torch.einsum("bvij,nj->bvni", inv_k, pixels)
    dirs_world = torch.einsum("bvtij,bvnj->bvtni", E_cam_to_world[..., :3, :3], dirs_cam)
    dirs_world = F.normalize(dirs_world, dim=-1, eps=1e-8)

    origin = E_cam_to_world[..., :3, 3].unsqueeze(-2)
    moment = torch.cross(origin.expand_as(dirs_world), dirs_world, dim=-1)

    plucker = torch.cat([dirs_world, moment], dim=-1)
    batch, views, steps = plucker.shape[:3]
    plucker = plucker.reshape(batch, views, steps, height, width, 6)
    return plucker.permute(0, 1, 2, 5, 3, 4).contiguous()
