from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random

import torch
from torch.utils.data import Dataset

from bev_wan.data.rig_parquet import (
    SEMANTIC_CAMERA_ORDER,
    SEMANTIC_TO_SENSOR,
    _raw_camera_intrinsics,
    _scaled_intrinsics,
    _sensor_to_vehicle,
    build_6cam_metadata,
    discover_uuid_dirs,
    filter_uuid_dirs,
    load_uuid_allowlist,
    read_timestamps,
)
from bev_wan.data.text_emb_cache import load_text_embedding_for_uuid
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
    return torch.tensor(
        [
            [scaled["fx"], 0.0, scaled["cx"]],
            [0.0, scaled["fy"], scaled["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )


@dataclass
class MultiViewDataConfig:
    data_root: Path
    text_emb_cache_root: Path
    uuid_allowlist_json: Path | None = None
    clip_length: int = 81
    output_size: tuple[int, int] = (384, 672)
    target_fps: int = 16
    clip_anchor_seconds: float = 10.0
    clip_jitter_seconds: float = 2.0
    max_items: int | None = None
    num_workers: int = 0


class SixCamMultiViewDataset(Dataset):
    def __init__(self, config: MultiViewDataConfig):
        self.config = config
        allowlist = load_uuid_allowlist(config.uuid_allowlist_json)
        uuid_dirs = filter_uuid_dirs(discover_uuid_dirs(config.data_root), allowlist)

        anchor_frame = int(config.clip_anchor_seconds * config.target_fps)
        required_frames = anchor_frame + config.clip_length
        filtered: list[Path] = []
        dropped_short = 0
        missing_per_uuid = 0
        for uuid_dir in uuid_dirs:
            metadata = build_6cam_metadata(uuid_dir)
            if not all(path.exists() for path in metadata.camera_video_paths.values()):
                continue
            if not all(path.exists() for path in metadata.camera_timestamp_paths.values()):
                continue
            total_frames = len(read_timestamps(metadata.camera_timestamp_paths["front"]))
            if total_frames < required_frames:
                dropped_short += 1
                continue
            filtered.append(uuid_dir)
            if not (config.text_emb_cache_root / "per_uuid" / f"{metadata.uuid}.pt").exists():
                missing_per_uuid += 1

        if config.max_items is not None:
            filtered = filtered[: config.max_items]

        self.uuid_dirs = filtered
        if not self.uuid_dirs:
            raise ValueError(f"no valid 6-camera UUIDs found under {config.data_root}")

        if dropped_short > 0:
            print(
                f"[dataset_multiview] warning: dropped {dropped_short} UUIDs shorter than "
                f"anchor+clip ({required_frames} frames)",
            )
        if missing_per_uuid > 0:
            print(
                f"[dataset_multiview] warning: {missing_per_uuid} selected UUIDs are missing per-uuid text "
                "embeddings; falling back to text_cache/default.pt",
            )

    def __len__(self) -> int:
        return len(self.uuid_dirs)

    def _sample_clip_start(self, total_frames: int) -> int:
        anchor_frame = int(self.config.clip_anchor_seconds * self.config.target_fps)
        jitter_frames = int(self.config.clip_jitter_seconds * self.config.target_fps)
        if jitter_frames == 0:
            start = anchor_frame
        else:
            start = random.randint(anchor_frame - jitter_frames, anchor_frame + jitter_frames)
        return max(0, min(start, total_frames - self.config.clip_length))

    def __getitem__(self, index: int) -> dict:
        uuid_dir = self.uuid_dirs[index]
        metadata = build_6cam_metadata(uuid_dir)

        front_timestamps = read_timestamps(metadata.camera_timestamp_paths["front"])
        clip_start = self._sample_clip_start(len(front_timestamps))
        source_indices = list(range(clip_start, clip_start + self.config.clip_length))
        source_clip_timestamps = [front_timestamps[idx] for idx in source_indices]

        all_frames = []
        all_intrinsics = []
        all_extrinsics = []

        for semantic_name in SEMANTIC_CAMERA_ORDER:
            camera_timestamps = read_timestamps(metadata.camera_timestamp_paths[semantic_name])
            frame_indices = _nearest_indices(camera_timestamps, source_clip_timestamps)
            frames = load_rgb_clip(
                metadata.camera_video_paths[semantic_name],
                frame_indices,
                output_size=self.config.output_size,
            ).div(255.0)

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
            all_intrinsics.append(intrinsics)
            all_extrinsics.append(extrinsics)

        text_emb, text_mask = load_text_embedding_for_uuid(
            self.config.text_emb_cache_root,
            metadata.uuid,
            fallback_name="default",
        )
        ego_pose = torch.eye(4, dtype=torch.float32).unsqueeze(0).expand(self.config.clip_length, -1, -1).clone()

        return {
            "uuid": metadata.uuid,
            "all_frames": torch.stack(all_frames, dim=0),
            "all_intrinsics": torch.stack(all_intrinsics, dim=0),
            "all_extrinsics": torch.stack(all_extrinsics, dim=0),
            "ego_pose": ego_pose,
            "text_emb": text_emb,
            "text_attention_mask": text_mask,
            "clip_start_frame": torch.tensor(clip_start, dtype=torch.long),
        }


def collate_6cam_multiview(samples: list[dict]) -> dict:
    batch: dict[str, object] = {"uuid": [sample["uuid"] for sample in samples]}
    tensor_keys = [
        "all_frames",
        "all_intrinsics",
        "all_extrinsics",
        "ego_pose",
        "text_emb",
        "text_attention_mask",
        "clip_start_frame",
    ]
    for key in tensor_keys:
        batch[key] = torch.stack([sample[key] for sample in samples], dim=0)
    return batch
