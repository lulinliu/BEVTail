from __future__ import annotations

import json
from pathlib import Path

import torch


def test_run_training_writes_log_and_checkpoint(monkeypatch, tmp_path: Path):
    from bev_wan.configs.default import DataConfig, LossScheduleConfig, ModelConfig, OptimConfig, RunConfig, TrainingConfig
    from bev_wan.training.collate import collate_6cam_wan
    from bev_wan.training.train import run_training
    from tests.integration.test_training_step_synthetic import build_test_components

    class StaticDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return 2

        def __getitem__(self, index: int) -> dict:
            del index
            height, width = 96, 168
            return {
                "uuid": "synthetic-smoke",
                "all_frames": torch.rand(6, 4, 3, height, width),
                "all_depths": torch.rand(6, 4, 1, height, width),
                "all_intrinsics": torch.eye(3).unsqueeze(0).expand(6, -1, -1).clone(),
                "all_extrinsics": torch.eye(4).unsqueeze(0).expand(6, -1, -1).clone(),
                "source_frames": torch.rand(1, 4, 3, height, width),
                "target_frames": torch.rand(5, 4, 3, height, width),
                "target_intrinsics": torch.eye(3).unsqueeze(0).expand(5, -1, -1).clone(),
                "target_extrinsics": torch.eye(4).unsqueeze(0).expand(5, -1, -1).clone(),
                "lidar_bev_gt": torch.rand(4, 1, 200, 200),
                "text_emb": torch.zeros(256, 4096, dtype=torch.bfloat16),
                "text_attention_mask": torch.ones(256, dtype=torch.bool),
            }

    monkeypatch.setattr("bev_wan.training.train.build_dataset", lambda config: StaticDataset())
    monkeypatch.setattr(
        "bev_wan.training.train.build_components",
        lambda config, device: build_test_components(device),
    )

    config = TrainingConfig(
        data=DataConfig(data_root=tmp_path, text_emb_cache_root=tmp_path / "text_cache"),
        model=ModelConfig(),
        optim=OptimConfig(learning_rate=1e-3, warmup_steps=1),
        loss_schedule=LossScheduleConfig(lambda_rgb=1.0, lambda_depth=0.1, lambda_graph_max=0.0),
        run=RunConfig(
            output_dir=tmp_path / "run",
            num_steps=2,
            save_every=1,
            preview_every=0,
            batch_size=1,
        ),
    )

    result = run_training(config, device=torch.device("cpu"), num_workers=0, collate_fn=collate_6cam_wan)

    log_path = Path(result["output_dir"]) / "train_log.jsonl"
    assert log_path.exists()
    entries = [json.loads(line) for line in log_path.read_text().splitlines()]
    assert len(entries) == 2
    assert all("loss" in entry for entry in entries)
    assert (Path(result["output_dir"]) / "checkpoints" / "step_000001.pt").exists()
    assert (Path(result["output_dir"]) / "checkpoints" / "step_000002.pt").exists()
