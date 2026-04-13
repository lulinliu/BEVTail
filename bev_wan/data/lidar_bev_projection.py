from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd
import torch

from bev_wan.data.rig_parquet import _sensor_to_vehicle


@lru_cache(maxsize=64)
def _read_lidar_table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def decode_lidar_points(lidar_path: Path, lidar_index: int) -> np.ndarray:
    table = _read_lidar_table(str(lidar_path))
    encoded = table.iloc[lidar_index]["draco_encoded_pointcloud"]
    point_cloud = DracoPy.decode(encoded)
    return np.asarray(point_cloud.points, dtype=np.float32)


def lidar_mid_timestamps(uuid_dir: Path) -> list[int]:
    lidar_path = uuid_dir / "lidar/lidar_top_360fov" / f"{uuid_dir.name}.lidar_top_360fov.parquet"
    table = _read_lidar_table(str(lidar_path))
    starts = table["spin_start_timestamp"].to_numpy(dtype=np.int64)
    ends = table["spin_end_timestamp"].to_numpy(dtype=np.int64)
    return ((starts + ends) // 2).astype(np.int64).tolist()


def project_points_to_bev(
    points_vehicle: torch.Tensor,
    *,
    bev_range: float = 50.0,
    resolution: float = 0.5,
    grid_size: int = 200,
) -> torch.Tensor:
    bev = torch.zeros((1, grid_size, grid_size), dtype=torch.float32)
    if points_vehicle.numel() == 0:
        return bev

    x = points_vehicle[:, 0]
    y = points_vehicle[:, 1]
    z = points_vehicle[:, 2]
    valid = (
        (x >= -bev_range)
        & (x < bev_range)
        & (y >= -bev_range)
        & (y < bev_range)
    )
    if not torch.any(valid):
        return bev

    x = x[valid]
    y = y[valid]
    z = z[valid]
    cols = ((x + bev_range) / resolution).floor().long()
    rows = ((y + bev_range) / resolution).floor().long()
    inside = (rows >= 0) & (rows < grid_size) & (cols >= 0) & (cols < grid_size)
    rows = rows[inside]
    cols = cols[inside]
    z = z[inside]
    if rows.numel() == 0:
        return bev

    flat_indices = rows * grid_size + cols
    flat_bev = torch.full((grid_size * grid_size,), float("-inf"), dtype=torch.float32)
    flat_bev.scatter_reduce_(0, flat_indices, z.to(torch.float32), reduce="amax", include_self=True)
    flat_bev[torch.isneginf(flat_bev)] = 0.0
    return flat_bev.view(1, grid_size, grid_size)


def project_lidar_index_to_bev(
    uuid_dir: Path,
    lidar_index: int,
    *,
    bev_range: float = 50.0,
    resolution: float = 0.5,
    grid_size: int = 200,
) -> torch.Tensor:
    points_lidar = decode_lidar_points(
        uuid_dir / "lidar/lidar_top_360fov" / f"{uuid_dir.name}.lidar_top_360fov.parquet",
        lidar_index,
    )
    lidar_to_vehicle = torch.from_numpy(_sensor_to_vehicle(uuid_dir, "lidar_top_360fov")).to(torch.float32)
    points_h = torch.cat(
        [
            torch.from_numpy(points_lidar).to(torch.float32),
            torch.ones((points_lidar.shape[0], 1), dtype=torch.float32),
        ],
        dim=1,
    )
    points_vehicle = (lidar_to_vehicle @ points_h.T).T[:, :3]
    return project_points_to_bev(
        points_vehicle,
        bev_range=bev_range,
        resolution=resolution,
        grid_size=grid_size,
    )


def build_lidar_bev_tensor(
    uuid_dir: Path,
    *,
    bev_range: float = 50.0,
    resolution: float = 0.5,
    grid_size: int = 200,
) -> torch.Tensor:
    lidar_path = uuid_dir / "lidar/lidar_top_360fov" / f"{uuid_dir.name}.lidar_top_360fov.parquet"
    table = _read_lidar_table(str(lidar_path))
    bev_frames = [
        project_lidar_index_to_bev(
            uuid_dir,
            lidar_index=i,
            bev_range=bev_range,
            resolution=resolution,
            grid_size=grid_size,
        )
        for i in range(len(table))
    ]
    return torch.stack(bev_frames, dim=0)
