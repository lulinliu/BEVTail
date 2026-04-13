from __future__ import annotations

import torch
import torch.nn.functional as F


def build_frustum_bev_mask(
    k: torch.Tensor,
    extrinsics: torch.Tensor,
    image_size: tuple[int, int],
    bev_range: float = 50.0,
    bev_resolution: float = 0.5,
) -> torch.Tensor:
    bev_size = int(2 * bev_range / bev_resolution)
    xs = torch.linspace(
        -bev_range + bev_resolution / 2.0,
        bev_range - bev_resolution / 2.0,
        bev_size,
        device=k.device,
    )
    ys = xs.clone()
    grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
    points_ego = torch.stack(
        [
            grid_x,
            grid_y,
            torch.zeros_like(grid_x),
            torch.ones_like(grid_x),
        ],
        dim=-1,
    ).reshape(-1, 4)

    vehicle_to_camera = torch.inverse(extrinsics.float())
    points_camera = (vehicle_to_camera @ points_ego.T).T
    z = points_camera[:, 2]
    u = k[0, 0] * points_camera[:, 0] / (z + 1e-6) + k[0, 2]
    v = k[1, 1] * points_camera[:, 1] / (z + 1e-6) + k[1, 2]
    height, width = image_size
    mask = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
    return mask.view(bev_size, bev_size)


def project_ego_to_image(
    points_ego: torch.Tensor,
    k: torch.Tensor,
    extrinsics: torch.Tensor,
    image_size: tuple[int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    vehicle_to_camera = torch.inverse(extrinsics.float())
    points_camera = (vehicle_to_camera @ points_ego.T).T
    z = points_camera[:, 2]
    u = k[0, 0] * points_camera[:, 0] / (z + 1e-6) + k[0, 2]
    v = k[1, 1] * points_camera[:, 1] / (z + 1e-6) + k[1, 2]
    height, width = image_size
    valid = (z > 0) & (u >= 0) & (u < width - 1) & (v >= 0) & (v < height - 1)
    return u, v, valid


def sample_image(
    image: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    image_size: tuple[int, int],
) -> torch.Tensor:
    height, width = image_size
    u_norm = (2.0 * u / max(width - 1, 1) - 1.0).clamp(-1.0, 1.0)
    v_norm = (2.0 * v / max(height - 1, 1) - 1.0).clamp(-1.0, 1.0)
    grid = torch.stack([u_norm, v_norm], dim=-1).view(1, -1, 1, 2)
    sampled = F.grid_sample(
        image.unsqueeze(0).float(),
        grid.float(),
        align_corners=True,
        mode="bilinear",
    )
    return sampled.squeeze(0).squeeze(-1)


def compute_view_graph_loss(
    all_views: torch.Tensor,
    cam_intrinsics: torch.Tensor,
    cam_extrinsics: torch.Tensor,
    edges: list[tuple[int, int]],
    min_overlap_cells: int = 100,
    image_size: tuple[int, int] = (384, 672),
    bev_range: float = 50.0,
    bev_resolution: float = 0.5,
) -> torch.Tensor:
    bsz, _, time_steps, _, _, _ = all_views.shape
    device = all_views.device
    total_loss = torch.tensor(0.0, device=device)
    count = 0

    for camera_i, camera_j in edges:
        for batch_index in range(bsz):
            mask_i = build_frustum_bev_mask(
                cam_intrinsics[batch_index, camera_i],
                cam_extrinsics[batch_index, camera_i],
                image_size=image_size,
                bev_range=bev_range,
                bev_resolution=bev_resolution,
            )
            mask_j = build_frustum_bev_mask(
                cam_intrinsics[batch_index, camera_j],
                cam_extrinsics[batch_index, camera_j],
                image_size=image_size,
                bev_range=bev_range,
                bev_resolution=bev_resolution,
            )
            overlap = mask_i & mask_j
            if int(overlap.sum().item()) < min_overlap_cells:
                continue

            cells = overlap.nonzero(as_tuple=False)
            points_ego = torch.stack(
                [
                    cells[:, 1].float() * bev_resolution - bev_range,
                    cells[:, 0].float() * bev_resolution - bev_range,
                    torch.zeros(cells.shape[0], device=device),
                    torch.ones(cells.shape[0], device=device),
                ],
                dim=-1,
            )

            u_i, v_i, valid_i = project_ego_to_image(
                points_ego,
                cam_intrinsics[batch_index, camera_i],
                cam_extrinsics[batch_index, camera_i],
                image_size=image_size,
            )
            u_j, v_j, valid_j = project_ego_to_image(
                points_ego,
                cam_intrinsics[batch_index, camera_j],
                cam_extrinsics[batch_index, camera_j],
                image_size=image_size,
            )
            valid = valid_i & valid_j
            if int(valid.sum().item()) < min_overlap_cells:
                continue

            for time_index in range(time_steps):
                rgb_i = sample_image(
                    all_views[batch_index, camera_i, time_index],
                    u_i[valid],
                    v_i[valid],
                    image_size=image_size,
                )
                rgb_j = sample_image(
                    all_views[batch_index, camera_j, time_index],
                    u_j[valid],
                    v_j[valid],
                    image_size=image_size,
                )
                total_loss = total_loss + (rgb_i - rgb_j).abs().mean()
                count += 1

    if count == 0:
        return torch.tensor(0.0, device=device)
    return total_loss / count
