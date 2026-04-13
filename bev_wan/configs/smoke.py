from __future__ import annotations

from pathlib import Path

from .default import DataConfig, LossScheduleConfig, ModelConfig, OptimConfig, RunConfig, TrainingConfig


def build_smoke_config(
    *,
    data_root: Path,
    output_dir: Path,
    text_emb_cache_root: Path,
    lidar_bev_cache_root: Path | None = None,
    camera_lidar_depth_cache_root: Path | None = None,
    uuid_allowlist_json: Path | None = None,
    max_items: int = 2,
    num_steps: int = 10,
    save_every: int = 10,
    preview_every: int = 0,
    batch_size: int = 1,
    learning_rate: float = 5e-5,
    num_workers: int = 0,
    seed: int = 42,
) -> TrainingConfig:
    return TrainingConfig(
        data=DataConfig(
            data_root=data_root,
            uuid_allowlist_json=uuid_allowlist_json,
            lidar_bev_cache_root=lidar_bev_cache_root,
            camera_lidar_depth_cache_root=camera_lidar_depth_cache_root,
            text_emb_cache_root=text_emb_cache_root,
            clip_length=8,
            output_size=(384, 672),
            max_items=max_items,
            num_workers=num_workers,
        ),
        model=ModelConfig(),
        optim=OptimConfig(
            learning_rate=learning_rate,
            weight_decay=0.1,
            betas=(0.9, 0.95),
            grad_clip=1.0,
            warmup_steps=max(1, min(10, num_steps)),
        ),
        loss_schedule=LossScheduleConfig(
            lambda_rgb=1.0,
            lambda_depth=0.1,
            lambda_graph_max=0.0,
            warmup_end=0,
            ramp_end=0,
        ),
        run=RunConfig(
            output_dir=output_dir,
            num_steps=num_steps,
            save_every=save_every,
            preview_every=preview_every,
            batch_size=batch_size,
            resume_from=None,
            seed=seed,
        ),
    )
