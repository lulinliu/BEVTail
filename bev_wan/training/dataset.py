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


def _load_cached_tensor(cache_path: Path) -> torch.Tensor | dict:
    if not cache_path.exists():
        raise FileNotFoundError(f"missing cache file: {cache_path}")
    cache_object = torch.load(cache_path, map_location="cpu", weights_only=False)
    if not isinstance(cache_object, (torch.Tensor, dict)):
        raise TypeError(f"expected tensor or payload cache at {cache_path}, found {type(cache_object).__name__}")
    return cache_object


def _select_cached_frames(cache_tensor: torch.Tensor, frame_indices: list[int], *, dtype: torch.dtype) -> torch.Tensor:
    index_tensor = torch.tensor(frame_indices, dtype=torch.long)
    selected = cache_tensor.index_select(0, index_tensor)
    return selected.to(dtype=dtype)


def _select_payload_frames(
    cache_payload: dict,
    frame_indices: list[int],
    *,
    dtype: torch.dtype,
    cache_path: Path,
) -> torch.Tensor:
    depth_sequence = cache_payload.get("depth_sequence")
    source_indices = cache_payload.get("source_indices")
    if not isinstance(depth_sequence, torch.Tensor):
        raise TypeError(f"expected payload depth_sequence tensor at {cache_path}")
    if not isinstance(source_indices, list) or not all(isinstance(index, int) for index in source_indices):
        raise TypeError(f"expected payload source_indices list[int] at {cache_path}")
    if depth_sequence.shape[0] != len(source_indices):
        raise ValueError(
            f"payload depth/source length mismatch at {cache_path}: "
            f"depth_frames={depth_sequence.shape[0]} source_indices={len(source_indices)}"
        )
    source_to_local = {source_index: local_index for local_index, source_index in enumerate(source_indices)}
    try:
        local_indices = [source_to_local[frame_index] for frame_index in frame_indices]
    except KeyError as exc:
        raise ValueError(f"requested frame index {exc.args[0]} missing from payload cache {cache_path}") from exc
    return _select_cached_frames(depth_sequence, local_indices, dtype=dtype)


def _payload_source_indices(cache_payload: dict, *, cache_path: Path) -> list[int]:
    source_indices = cache_payload.get("source_indices")
    if not isinstance(source_indices, list) or not all(isinstance(index, int) for index in source_indices):
        raise TypeError(f"expected payload source_indices list[int] at {cache_path}")
    return source_indices


def _valid_payload_clip_starts(source_indices: list[int], clip_length: int, *, cache_path: Path) -> list[int]:
    if clip_length <= 0:
        raise ValueError(f"clip_length must be positive, got {clip_length}")
    if len(source_indices) < clip_length:
        raise ValueError(
            f"payload cache at {cache_path} is too short for clip_length={clip_length}: "
            f"available_frames={len(source_indices)}"
        )
    starts: list[int] = []
    for offset in range(len(source_indices) - clip_length + 1):
        window = source_indices[offset : offset + clip_length]
        if all(right == left + 1 for left, right in zip(window, window[1:])):
            starts.append(window[0])
    if not starts:
        raise ValueError(f"payload cache at {cache_path} has no contiguous window for clip_length={clip_length}")
    return starts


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

    def _front_depth_cache(self, uuid: str) -> tuple[Path, torch.Tensor | dict] | None:
        if self.config.camera_lidar_depth_cache_root is None:
            return None
        cache_path = Path(self.config.camera_lidar_depth_cache_root) / uuid / "front_depth.pt"
        return cache_path, _load_cached_tensor(cache_path)

    def _load_camera_depth_frames(
        self,
        uuid: str,
        semantic_name: str,
        *,
        frame_indices: list[int],
        lidar_indices: list[int],
        cache_object: torch.Tensor | dict | None = None,
    ) -> torch.Tensor:
        if self.config.camera_lidar_depth_cache_root is None:
            raise FileNotFoundError("camera_lidar_depth_cache_root is not configured")
        cache_path = Path(self.config.camera_lidar_depth_cache_root) / uuid / f"{semantic_name}_depth.pt"
        if cache_object is None:
            cache_object = _load_cached_tensor(cache_path)
        if isinstance(cache_object, dict):
            return _select_payload_frames(cache_object, frame_indices, dtype=torch.float32, cache_path=cache_path)
        return _select_cached_frames(cache_object, lidar_indices, dtype=torch.float32)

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
        front_cache = self._front_depth_cache(metadata.uuid)
        front_cache_path = None
        front_cache_object = None
        if front_cache is not None:
            front_cache_path, front_cache_object = front_cache

        if isinstance(front_cache_object, dict):
            valid_starts = _valid_payload_clip_starts(
                _payload_source_indices(front_cache_object, cache_path=front_cache_path),
                self.config.clip_length,
                cache_path=front_cache_path,
            )
            start_index = random.choice(valid_starts)
        else:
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
                cache_object = front_cache_object if semantic_name == "front" else None
                depth_frames_tensor = self._load_camera_depth_frames(
                    metadata.uuid,
                    semantic_name,
                    frame_indices=frame_indices,
                    lidar_indices=lidar_indices,
                    cache_object=cache_object,
                )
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
