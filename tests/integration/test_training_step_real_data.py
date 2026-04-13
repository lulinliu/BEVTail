from __future__ import annotations

import pytest

from bev_wan.configs.default import DataConfig

from .test_training_step_synthetic import build_test_components


@pytest.mark.requires_real_data
def test_real_data_one_step(device, real_data_root, sample_uuid_dir, text_cache_root):
    if not sample_uuid_dir.exists():
        pytest.skip("sample uuid not available")

    from bev_wan.training.collate import collate_6cam_wan
    from bev_wan.training.dataset import SixCamBEVDataset
    from bev_wan.training.forward import training_step
    from bev_wan.training.schedulers import FlowMatchScheduler

    dataset = SixCamBEVDataset(
        config=DataConfig(
            data_root=real_data_root,
            clip_length=8,
            output_size=(384, 672),
            max_items=1,
            text_emb_cache_root=text_cache_root,
        )
    )
    batch = collate_6cam_wan([dataset[0]])
    components = build_test_components(device)
    scheduler = FlowMatchScheduler(shift=5.0)

    loss_dict = training_step(
        batch,
        components,
        scheduler,
        {"rgb": 1.0, "depth": 0.1, "graph": 0.0},
    )

    assert loss_dict["loss"].isfinite()
