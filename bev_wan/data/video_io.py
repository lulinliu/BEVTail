from __future__ import annotations

import torch

from bev_wan.data.rig_parquet import read_video_clip


def load_rgb_clip(video_path, frame_indices: list[int], output_size: tuple[int, int]) -> torch.Tensor:
    return read_video_clip(video_path, frame_indices, output_size=output_size).float()
