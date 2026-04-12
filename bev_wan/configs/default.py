from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


@dataclass
class DataConfig:
    data_root: Path
    uuid_allowlist_json: Path | None = None
    lidar_bev_cache_root: Path | None = None
    camera_lidar_depth_cache_root: Path | None = None
    text_emb_cache_root: Path | None = None
    clip_length: int = 8
    output_size: tuple[int, int] = (384, 672)
    max_items: int | None = None
    num_workers: int = 4


@dataclass
class ModelConfig:
    wan_transformer_path: Path = _repo_root() / "checkpoints" / "Wan2.1-T2V-14B"
    wan_vae_path: Path = _repo_root() / "checkpoints" / "Wan2.1-T2V-14B" / "Wan2.1_VAE.pth"
    umt5_path: Path = _repo_root() / "checkpoints" / "Wan2.1-T2V-14B" / "models_t5_umt5-xxl-enc-bf16.pth"

    wan_inner_dim: int = 5120
    wan_num_blocks: int = 40
    perceiver_insert_every: int = 2
    exchange_insert_at: tuple[int, ...] = (7, 15, 23, 31, 39)
    bev_lss_channels: int = 64
    bev_backbone_channels: int = 128
    num_target_views: int = 5


@dataclass
class OptimConfig:
    learning_rate: float = 5e-5
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_steps: int = 500


@dataclass
class LossScheduleConfig:
    lambda_rgb: float = 1.0
    lambda_depth: float = 0.1
    lambda_graph_max: float = 0.1
    warmup_end: int = 3000
    ramp_end: int = 15000


@dataclass
class RunConfig:
    output_dir: Path
    num_steps: int = 40000
    save_every: int = 2000
    preview_every: int = 500
    batch_size: int = 1
    resume_from: Path | None = None
    seed: int = 42


@dataclass
class TrainingConfig:
    data: DataConfig
    model: ModelConfig
    optim: OptimConfig
    loss_schedule: LossScheduleConfig
    run: RunConfig
