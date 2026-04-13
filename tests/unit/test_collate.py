from __future__ import annotations

import torch


def _sample(idx: int) -> dict:
    value = float(idx)
    return {
        "uuid": f"uuid-{idx}",
        "all_frames": torch.full((6, 8, 3, 384, 672), value, dtype=torch.float32),
        "all_depths": torch.full((6, 8, 1, 384, 672), value, dtype=torch.float32),
        "all_intrinsics": torch.full((6, 3, 3), value, dtype=torch.float32),
        "all_extrinsics": torch.full((6, 4, 4), value, dtype=torch.float32),
        "source_frames": torch.full((1, 8, 3, 384, 672), value, dtype=torch.float32),
        "target_frames": torch.full((5, 8, 3, 384, 672), value, dtype=torch.float32),
        "target_intrinsics": torch.full((5, 3, 3), value, dtype=torch.float32),
        "target_extrinsics": torch.full((5, 4, 4), value, dtype=torch.float32),
        "lidar_bev_gt": torch.full((8, 1, 200, 200), value, dtype=torch.float32),
        "text_emb": torch.full((256, 4096), value, dtype=torch.bfloat16),
        "text_attention_mask": torch.ones(256, dtype=torch.bool),
    }


def test_collate_6cam_wan_stacks_batch_dimension():
    from bev_wan.training.collate import collate_6cam_wan

    batch = collate_6cam_wan([_sample(0), _sample(1), _sample(2)])

    assert batch["uuid"] == ["uuid-0", "uuid-1", "uuid-2"]
    assert batch["all_frames"].shape == (3, 6, 8, 3, 384, 672)
    assert batch["all_depths"].shape == (3, 6, 8, 1, 384, 672)
    assert batch["all_intrinsics"].shape == (3, 6, 3, 3)
    assert batch["all_extrinsics"].shape == (3, 6, 4, 4)
    assert batch["source_frames"].shape == (3, 1, 8, 3, 384, 672)
    assert batch["target_frames"].shape == (3, 5, 8, 3, 384, 672)
    assert batch["target_intrinsics"].shape == (3, 5, 3, 3)
    assert batch["target_extrinsics"].shape == (3, 5, 4, 4)
    assert batch["lidar_bev_gt"].shape == (3, 8, 1, 200, 200)
    assert batch["text_emb"].shape == (3, 256, 4096)
    assert batch["text_emb"].dtype == torch.bfloat16
    assert batch["text_attention_mask"].shape == (3, 256)
    assert batch["text_attention_mask"].dtype == torch.bool
    assert torch.isclose(batch["all_frames"][2, 0, 0, 0, 0, 0], torch.tensor(2.0))
