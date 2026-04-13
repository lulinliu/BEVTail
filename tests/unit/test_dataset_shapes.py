from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bev_wan.configs.default import DataConfig


@pytest.fixture
def text_cache_root(tmp_path: Path) -> Path:
    root = tmp_path / "text_cache"
    root.mkdir()
    payload = {
        "emb": torch.zeros(256, 4096, dtype=torch.bfloat16),
        "mask": torch.ones(256, dtype=torch.bool),
    }
    torch.save(payload, root / "default.pt")
    return root


@pytest.mark.requires_real_data
def test_dataset_returns_contract_shapes_for_real_uuid(
    real_data_root: Path,
    sample_uuid: str,
    sample_uuid_dir: Path,
    text_cache_root: Path,
):
    if not sample_uuid_dir.exists():
        pytest.skip("sample uuid not available")

    from bev_wan.training.dataset import SixCamBEVDataset

    dataset = SixCamBEVDataset(
        config=DataConfig(
            data_root=real_data_root,
            clip_length=8,
            output_size=(384, 672),
            max_items=1,
            text_emb_cache_root=text_cache_root,
        )
    )

    sample = dataset[0]

    assert sample["uuid"] == sample_uuid
    assert sample["all_frames"].shape == (6, 8, 3, 384, 672)
    assert sample["all_frames"].dtype == torch.float32
    assert sample["all_depths"].shape == (6, 8, 1, 384, 672)
    assert sample["all_depths"].dtype == torch.float32
    assert sample["all_intrinsics"].shape == (6, 3, 3)
    assert sample["all_intrinsics"].dtype == torch.float32
    assert sample["all_extrinsics"].shape == (6, 4, 4)
    assert sample["all_extrinsics"].dtype == torch.float32
    assert sample["source_frames"].shape == (1, 8, 3, 384, 672)
    assert torch.equal(sample["source_frames"], sample["all_frames"][0:1])
    assert sample["target_frames"].shape == (5, 8, 3, 384, 672)
    assert torch.equal(sample["target_frames"], sample["all_frames"][1:6])
    assert sample["target_intrinsics"].shape == (5, 3, 3)
    assert torch.equal(sample["target_intrinsics"], sample["all_intrinsics"][1:6])
    assert sample["target_extrinsics"].shape == (5, 4, 4)
    assert torch.equal(sample["target_extrinsics"], sample["all_extrinsics"][1:6])
    assert sample["lidar_bev_gt"].shape == (8, 1, 200, 200)
    assert sample["lidar_bev_gt"].dtype == torch.float32
    assert sample["text_emb"].shape == (256, 4096)
    assert sample["text_emb"].dtype == torch.bfloat16
    assert sample["text_attention_mask"].shape == (256,)
    assert sample["text_attention_mask"].dtype == torch.bool
    assert sample["all_frames"].min().item() >= 0.0
    assert sample["all_frames"].max().item() <= 1.0
