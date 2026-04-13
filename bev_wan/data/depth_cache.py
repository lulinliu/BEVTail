from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd
import torch

from bev_wan.data.rig_parquet import (
    SEMANTIC_TO_SENSOR,
    _raw_camera_intrinsics,
    _scaled_intrinsics,
    _sensor_to_vehicle,
)


@lru_cache(maxsize=64)
def _read_lidar_table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def _decode_lidar_points(lidar_path: Path, lidar_index: int) -> np.ndarray:
    table = _read_lidar_table(str(lidar_path))
    encoded = table.iloc[lidar_index]["draco_encoded_pointcloud"]
    point_cloud = DracoPy.decode(encoded)
    return np.asarray(point_cloud.points, dtype=np.float32)


def project_lidar_to_camera_depth(
    uuid_dir: Path,
    semantic_camera: str,
    lidar_index: int,
    output_size: tuple[int, int],
    *,
    intrinsics_path: Path,
    extrinsics_path: Path,
) -> torch.Tensor:
    sensor_name = SEMANTIC_TO_SENSOR[semantic_camera]
    lidar_path = uuid_dir / "lidar/lidar_top_360fov" / f"{uuid_dir.name}.lidar_top_360fov.parquet"
    points_lidar = _decode_lidar_points(lidar_path, lidar_index)
    raw_intrinsics = _raw_camera_intrinsics(uuid_dir, sensor_name, intrinsics_path=intrinsics_path)
    intrinsics = _scaled_intrinsics(raw_intrinsics, output_size)
    lidar_to_vehicle = _sensor_to_vehicle(uuid_dir, "lidar_top_360fov")
    camera_to_vehicle = _sensor_to_vehicle(uuid_dir, sensor_name, extrinsics_path=extrinsics_path)
    return project_points_to_camera_depth(points_lidar, lidar_to_vehicle, camera_to_vehicle, intrinsics)


def project_points_to_camera_depth(
    points_lidar: np.ndarray,
    lidar_to_vehicle: np.ndarray,
    camera_to_vehicle: np.ndarray,
    intrinsics: dict[str, float],
) -> torch.Tensor:
    points_h = np.concatenate(
        [points_lidar.astype(np.float64), np.ones((points_lidar.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    camera_from_lidar = np.linalg.inv(camera_to_vehicle) @ lidar_to_vehicle
    points_camera = (camera_from_lidar @ points_h.T).T[:, :3]

    valid = points_camera[:, 2] > 1e-3
    if not np.any(valid):
        return torch.zeros((1, int(intrinsics["height"]), int(intrinsics["width"])), dtype=torch.float32)

    points_camera = points_camera[valid]
    u = intrinsics["fx"] * points_camera[:, 0] / points_camera[:, 2] + intrinsics["cx"]
    v = intrinsics["fy"] * points_camera[:, 1] / points_camera[:, 2] + intrinsics["cy"]
    width = int(intrinsics["width"])
    height = int(intrinsics["height"])
    u_int = np.round(u).astype(np.int64)
    v_int = np.round(v).astype(np.int64)
    in_bounds = (u_int >= 0) & (u_int < width) & (v_int >= 0) & (v_int < height)
    u_int = u_int[in_bounds]
    v_int = v_int[in_bounds]
    depths = points_camera[in_bounds, 2].astype(np.float32)

    depth_flat = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(depth_flat, v_int * width + u_int, depths)
    depth = depth_flat.reshape(height, width)
    depth[~np.isfinite(depth)] = 0.0
    return torch.from_numpy(depth).unsqueeze(0).float()


def build_camera_depth_tensor(
    uuid_dir: Path,
    semantic_camera: str,
    output_size: tuple[int, int],
    *,
    intrinsics_path: Path,
    extrinsics_path: Path,
) -> torch.Tensor:
    lidar_path = uuid_dir / "lidar/lidar_top_360fov" / f"{uuid_dir.name}.lidar_top_360fov.parquet"
    table = _read_lidar_table(str(lidar_path))
    depth_frames = [
        project_lidar_to_camera_depth(
            uuid_dir,
            semantic_camera,
            lidar_index=i,
            output_size=output_size,
            intrinsics_path=intrinsics_path,
            extrinsics_path=extrinsics_path,
        )
        for i in range(len(table))
    ]
    return torch.stack(depth_frames, dim=0)


def build_all_camera_depth_tensors(
    uuid_dir: Path,
    semantic_cameras: tuple[str, ...],
    output_size: tuple[int, int],
    *,
    intrinsics_path: Path,
    extrinsics_path: Path,
) -> dict[str, torch.Tensor]:
    lidar_path = uuid_dir / "lidar/lidar_top_360fov" / f"{uuid_dir.name}.lidar_top_360fov.parquet"
    table = _read_lidar_table(str(lidar_path))
    lidar_to_vehicle = _sensor_to_vehicle(uuid_dir, "lidar_top_360fov")

    camera_intrinsics = {
        semantic_name: _scaled_intrinsics(
            _raw_camera_intrinsics(
                uuid_dir,
                SEMANTIC_TO_SENSOR[semantic_name],
                intrinsics_path=intrinsics_path,
            ),
            output_size,
        )
        for semantic_name in semantic_cameras
    }
    camera_to_vehicle = {
        semantic_name: _sensor_to_vehicle(
            uuid_dir,
            SEMANTIC_TO_SENSOR[semantic_name],
            extrinsics_path=extrinsics_path,
        )
        for semantic_name in semantic_cameras
    }
    depth_frames = {semantic_name: [] for semantic_name in semantic_cameras}

    for lidar_index in range(len(table)):
        points_lidar = _decode_lidar_points(lidar_path, lidar_index)
        for semantic_name in semantic_cameras:
            depth_frames[semantic_name].append(
                project_points_to_camera_depth(
                    points_lidar,
                    lidar_to_vehicle,
                    camera_to_vehicle[semantic_name],
                    camera_intrinsics[semantic_name],
                )
            )

    return {
        semantic_name: torch.stack(frames, dim=0)
        for semantic_name, frames in depth_frames.items()
    }
