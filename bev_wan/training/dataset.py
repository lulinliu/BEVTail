from __future__ import annotations

from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from bev_wan.configs.default import DataConfig
from bev_wan.data.depth_cache import project_lidar_to_camera_depth
from bev_wan.data.lidar_bev_projection import lidar_mid_timestamps, project_lidar_index_to_bev
from bev_wan.data.rig_parquet import (
    SEMANTIC_CAMERA_ORDER,
    SEMANTIC_TO_SENSOR,
    TARGET_CAMERA_ORDER,
    _raw_camera_intrinsics,
    _scaled_intrinsics,
    _sensor_to_vehicle,
    build_6cam_metadata,
    discover_uuid_dirs,
    filter_uuid_dirs,
    load_uuid_allowlist,
    read_timestamps,
)
from bev_wan.data.text_emb_cache import load_text_embedding
from bev_wan.data.video_io import load_rgb_clip


def _nearest_indices(reference_timestamps: list[int], query_timestamps: list[int]) -> list[int]:
    query = torch.tensor(query_timestamps, dtype=torch.int64)
    ref = torch.tensor(reference_timestamps, dtype=torch.int64)
    indices: list[int] = []
    for timestamp in query:
        indices.append(int(torch.argmin(torch.abs(ref - timestamp)).item()))
    return indices


def _intrinsics_matrix(raw_intrinsics: dict[str, float], output_size: tuple[int, int]) -> torch.Tensor:
    scaled = _scaled_intrinsics(raw_intrinsics, output_size)
    matrix = torch.tensor(
        [
            [scaled["fx"], 0.0, scaled["cx"]],
            [0.0, scaled["fy"], scaled["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )
    return matrix


def _load_cached_tensor(cache_path: Path) -> torch.Tensor:
    if not cache_path.exists():
        raise FileNotFoundError(f"missing cache file: {cache_path}")
    tensor = torch.load(cache_path, map_location="cpu", weights_only=False)
    if not isinstance(tensor, torch.Tensor):
        raise TypeError(f"expected tensor cache at {cache_path}, found {type(tensor).__name__}")
    return tensor


def _select_cached_frames(cache_tensor: torch.Tensor, frame_indices: list[int], *, dtype: torch.dtype) -> torch.Tensor:
    index_tensor = torch.tensor(frame_indices, dtype=torch.long)
    selected = cache_tensor.index_select(0, index_tensor)
    return selected.to(dtype=dtype)


class SixCamBEVDataset(Dataset):
    def __init__(self, config: DataConfig):
        self.config = config
        allowlist = load_uuid_allowlist(config.uuid_allowlist_json)
        uuid_dirs = filter_uuid_dirs(discover_uuid_dirs(config.data_root), allowlist)
        if config.max_items is not None:
            uuid_dirs = uuid_dirs[: config.max_items]
        self.uuid_dirs = uuid_dirs
        if not self.uuid_dirs:
            raise ValueError(f"no uuid dirs found under {config.data_root}")

    def __len__(self) -> int:
        return len(self.uuid_dirs)

    def _load_camera_depth_frames(self, uuid: str, semantic_name: str, lidar_indices: list[int]) -> torch.Tensor:
        if self.config.camera_lidar_depth_cache_root is None:
            raise FileNotFoundError("camera_lidar_depth_cache_root is not configured")
        cache_path = Path(self.config.camera_lidar_depth_cache_root) / uuid / f"{semantic_name}_depth.pt"
        cache_tensor = _load_cached_tensor(cache_path)
        return _select_cached_frames(cache_tensor, lidar_indices, dtype=torch.float32)

    def _load_lidar_bev_frames(self, uuid: str, lidar_indices: list[int]) -> torch.Tensor:
        if self.config.lidar_bev_cache_root is None:
            raise FileNotFoundError("lidar_bev_cache_root is not configured")
        cache_path = Path(self.config.lidar_bev_cache_root) / f"{uuid}.pt"
        cache_tensor = _load_cached_tensor(cache_path)
        return _select_cached_frames(cache_tensor, lidar_indices, dtype=torch.float32)

    def __getitem__(self, index: int) -> dict:
        uuid_dir = self.uuid_dirs[index]
        metadata = build_6cam_metadata(uuid_dir)
        source_timestamps = read_timestamps(metadata.camera_timestamp_paths["front"])
        max_start = len(source_timestamps) - self.config.clip_length
        if max_start < 0:
            raise ValueError(f"clip_length={self.config.clip_length} exceeds {metadata.uuid} frame count")
        start_index = random.randint(0, max_start) if max_start > 0 else 0
        source_indices = list(range(start_index, start_index + self.config.clip_length))
        source_clip_timestamps = [source_timestamps[i] for i in source_indices]
        lidar_indices = _nearest_indices(lidar_mid_timestamps(uuid_dir), source_clip_timestamps)

        all_frames = []
        all_depths = []
        all_intrinsics = []
        all_extrinsics = []

        for semantic_name in SEMANTIC_CAMERA_ORDER:
            target_timestamps = read_timestamps(metadata.camera_timestamp_paths[semantic_name])
            frame_indices = _nearest_indices(target_timestamps, source_clip_timestamps)
            frames = load_rgb_clip(
                metadata.camera_video_paths[semantic_name],
                frame_indices,
                output_size=self.config.output_size,
            )
            if self.config.camera_lidar_depth_cache_root is not None:
                depth_frames_tensor = self._load_camera_depth_frames(metadata.uuid, semantic_name, lidar_indices)
            else:
                depth_frames_tensor = torch.stack(
                    [
                        project_lidar_to_camera_depth(
                            uuid_dir,
                            semantic_name,
                            lidar_index=lidar_index,
                            output_size=self.config.output_size,
                            intrinsics_path=metadata.intrinsics_path,
                            extrinsics_path=metadata.extrinsics_path,
                        )
                        for lidar_index in lidar_indices
                    ],
                    dim=0,
                )
            sensor_name = SEMANTIC_TO_SENSOR[semantic_name]
            raw_intrinsics = _raw_camera_intrinsics(
                uuid_dir,
                sensor_name,
                intrinsics_path=metadata.intrinsics_path,
            )
            intrinsics = _intrinsics_matrix(raw_intrinsics, self.config.output_size)
            extrinsics = torch.from_numpy(
                _sensor_to_vehicle(uuid_dir, sensor_name, extrinsics_path=metadata.extrinsics_path)
            ).to(torch.float32)

            all_frames.append(frames)
            all_depths.append(depth_frames_tensor)
            all_intrinsics.append(intrinsics)
            all_extrinsics.append(extrinsics)

        if self.config.lidar_bev_cache_root is not None:
            lidar_bev_gt = self._load_lidar_bev_frames(metadata.uuid, lidar_indices)
        else:
            lidar_bev_gt = torch.stack(
                [project_lidar_index_to_bev(uuid_dir, lidar_index) for lidar_index in lidar_indices],
                dim=0,
            )

        if self.config.text_emb_cache_root is None:
            raise ValueError("text_emb_cache_root must be configured")
        text_emb, text_mask = load_text_embedding(Path(self.config.text_emb_cache_root))

        all_frames_tensor = torch.stack(all_frames, dim=0)
        all_depths_tensor = torch.stack(all_depths, dim=0)
        all_intrinsics_tensor = torch.stack(all_intrinsics, dim=0)
        all_extrinsics_tensor = torch.stack(all_extrinsics, dim=0)

        return {
            "uuid": metadata.uuid,
            "all_frames": all_frames_tensor,
            "all_depths": all_depths_tensor,
            "all_intrinsics": all_intrinsics_tensor,
            "all_extrinsics": all_extrinsics_tensor,
            "source_frames": all_frames_tensor[0:1],
            "target_frames": all_frames_tensor[1:6],
            "target_intrinsics": all_intrinsics_tensor[1:6],
            "target_extrinsics": all_extrinsics_tensor[1:6],
            "lidar_bev_gt": lidar_bev_gt,
            "text_emb": text_emb,
            "text_attention_mask": text_mask,
        }
