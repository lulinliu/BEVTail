from __future__ import annotations

import torch


def collate_6cam_wan(samples: list[dict]) -> dict:
    batch: dict[str, object] = {"uuid": [sample["uuid"] for sample in samples]}
    tensor_keys = [
        "all_frames",
        "all_depths",
        "all_intrinsics",
        "all_extrinsics",
        "source_frames",
        "target_frames",
        "target_intrinsics",
        "target_extrinsics",
        "lidar_bev_gt",
        "text_emb",
        "text_attention_mask",
    ]
    for key in tensor_keys:
        batch[key] = torch.stack([sample[key] for sample in samples], dim=0)
    return batch
