from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import sys

import pandas as pd


TRAJECTORY_CRAFTER_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter")
if str(TRAJECTORY_CRAFTER_ROOT) not in sys.path:
    sys.path.insert(0, str(TRAJECTORY_CRAFTER_ROOT))

from training.geometry_rig import (  # type: ignore[attr-defined]
    _raw_camera_intrinsics,
    _scaled_intrinsics,
    _sensor_to_vehicle,
    read_video_clip,
)
from training.rig_parquet import (  # type: ignore[attr-defined]
    discover_uuid_dirs,
    filter_uuid_dirs,
    load_uuid_allowlist,
)


SEMANTIC_CAMERA_ORDER: tuple[str, ...] = (
    "front",
    "front_left",
    "front_right",
    "rear_left",
    "rear_right",
    "rear",
)
TARGET_CAMERA_ORDER: tuple[str, ...] = SEMANTIC_CAMERA_ORDER[1:]
SEMANTIC_TO_SENSOR: dict[str, str] = {
    "front": "camera_front_wide_120fov_undistorted",
    "front_left": "camera_cross_left_120fov_undistorted",
    "front_right": "camera_cross_right_120fov_undistorted",
    "rear_left": "camera_rear_left_70fov_undistorted",
    "rear_right": "camera_rear_right_70fov_undistorted",
    "rear": "camera_rear_tele_30fov_undistorted",
}


@dataclass(frozen=True)
class SixCamMetadata:
    uuid: str
    uuid_dir: Path
    camera_root: Path
    intrinsics_path: Path
    extrinsics_path: Path
    lidar_path: Path
    camera_video_paths: dict[str, Path]
    camera_timestamp_paths: dict[str, Path]


def _first_existing(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


def build_6cam_metadata(uuid_dir: Path) -> SixCamMetadata:
    uuid = uuid_dir.name
    rig_root = _first_existing(
        uuid_dir / "all_views_undistorted_simplecalib",
        uuid_dir / "all_views_undistorted",
    )
    camera_root = rig_root / "camera"
    intrinsics_path = _first_existing(
        rig_root / "calibration/camera_intrinsics/camera_intrinsics.parquet",
        uuid_dir / "calibration/camera_intrinsics/camera_intrinsics.parquet",
    )
    extrinsics_path = _first_existing(
        rig_root / "calibration/sensor_extrinsics/sensor_extrinsics.parquet",
        uuid_dir / "calibration/sensor_extrinsics/sensor_extrinsics.parquet",
    )
    lidar_path = uuid_dir / "lidar/lidar_top_360fov" / f"{uuid}.lidar_top_360fov.parquet"

    camera_video_paths: dict[str, Path] = {}
    camera_timestamp_paths: dict[str, Path] = {}
    for semantic_name, sensor_name in SEMANTIC_TO_SENSOR.items():
        camera_dir = camera_root / sensor_name
        camera_video_paths[semantic_name] = camera_dir / f"{uuid}.{sensor_name}.mp4"
        camera_timestamp_paths[semantic_name] = camera_dir / f"{uuid}.{sensor_name}.timestamps.parquet"

    return SixCamMetadata(
        uuid=uuid,
        uuid_dir=uuid_dir,
        camera_root=camera_root,
        intrinsics_path=intrinsics_path,
        extrinsics_path=extrinsics_path,
        lidar_path=lidar_path,
        camera_video_paths=camera_video_paths,
        camera_timestamp_paths=camera_timestamp_paths,
    )


@lru_cache(maxsize=256)
def read_timestamps(path: Path) -> list[int]:
    frame_table = pd.read_parquet(path)
    return frame_table["timestamp"].astype("int64").tolist()
