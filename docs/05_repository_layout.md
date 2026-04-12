# 05. Repository Layout

## 1. Top-Level Repository

The implementation repo lives at `/scratch/project/prj-02-phai-lab/lulin/longtail/BEV_WAN/`:

```
BEV_WAN/                                # repo root
├── Wan2.1/                             # official Wan2.1 code (reference)
├── docs/                               # this design doc set
│   ├── README.md
│   ├── 00_project_overview.md ... 07_testing_strategy.md
│   └── modules/
├── bev_wan/                            # our package (implement here)
├── checkpoints/                        # Wan2.1 14B + Wan-VAE + umT5 downloads
├── runs/                               # training outputs
├── text_cache/                         # precomputed umT5 embeddings
├── requirements_bev_wan.txt
└── pyproject.toml
```

## 2. Package Directory Structure

All new code lives under a single top-level package `bev_wan/`:

```
bev_wan/
├── __init__.py
├── README.md                           # Points to ../docs/
│
├── configs/
│   ├── __init__.py
│   ├── default.py                      # Hyperparameter dataclasses
│   ├── smoke.py                        # Minimal config for smoke tests
│   └── wan14b_384x672.yaml             # Production config
│
├── models/
│   ├── __init__.py
│   ├── wan_backbone.py                 # Loads Wan2.1 14B, freezes, exposes hooks
│   ├── wan_vae.py                      # Wan-VAE bridge (encode/decode)
│   ├── umt5_bridge.py                  # umT5 loading + encoding utilities
│   ├── lss_encoder.py                  # Lift-Splat-Shoot: 2D features → 3D → BEV
│   ├── bev_backbone.py                 # ResNet-like refinement on BEV grid
│   ├── bev_encoder.py                  # Composes LSS + backbone
│   ├── frustum_sampler.py              # Per-camera BEV → token grid
│   ├── bev_token_projector.py          # Linear 128 → 5120
│   ├── perceiver_ca.py                 # Perceiver cross-attention (dim=5120)
│   ├── cross_view_exchange.py          # Multi-view info exchange
│   ├── pose_mlp.py                     # Camera pose 25 → 5120
│   ├── bev_depth_head.py               # Conv2d depth head on BEV
│   └── wan_bev_decoder.py              # Orchestrates backbone + injections
│
├── training/
│   ├── __init__.py
│   ├── dataset.py                      # SixCamBEVDataset
│   ├── collate.py                      # collate_6cam_wan
│   ├── forward.py                      # training_step + loss computation
│   ├── losses/
│   │   ├── __init__.py
│   │   ├── flow_match.py               # FM loss helpers
│   │   ├── depth_bev.py                # L_depth implementation
│   │   └── view_graph.py               # L_graph using BEV overlaps
│   ├── schedulers.py                   # Flow Matching scheduler wrapper
│   ├── freeze.py                       # Freeze policy + verification
│   ├── optim.py                        # Optimizer + LR schedule builders
│   ├── distributed.py                  # FSDP setup
│   ├── checkpoint.py                   # Save/load with state separation
│   ├── preview.py                      # Preview video generation
│   └── train.py                        # Main training entrypoint
│
├── inference/
│   ├── __init__.py
│   ├── sampler.py                      # Euler step wrapper
│   ├── teacher.py                      # run_teacher_inference
│   ├── student.py                      # (v2) run_student_inference
│   └── batch_infer.py                  # CLI for offline batch inference
│
├── data/
│   ├── __init__.py
│   ├── rig_parquet.py                  # Reuse existing rig discovery logic
│   ├── video_io.py                     # Decoding + resize helpers
│   ├── lidar_bev_projection.py         # Build lidar_bev_gt for training
│   ├── depth_cache.py                  # LiDAR/DepthCrafter cache readers
│   └── text_emb_cache.py               # Precomputed umT5 embeddings
│
├── scripts/
│   ├── download_wan21.sh               # Fetch Wan2.1 14B + VAE + umT5
│   ├── precompute_text_emb.py          # Build text embedding cache
│   ├── build_lidar_bev_cache.py        # Build lidar_bev_gt cache
│   ├── build_camera_lidar_depth_cache.py # Build LiDAR projected per camera
│   ├── smoke_test.sh                   # End-to-end smoke
│   ├── launch_training.sh              # sbatch wrapper
│   └── eval_preview.py                 # Standalone preview generation
│
└── tests/
    ├── __init__.py
    ├── conftest.py                     # pytest fixtures (tiny models, etc.)
    ├── unit/
    │   ├── test_wan_backbone_load.py
    │   ├── test_wan_vae_roundtrip.py
    │   ├── test_lss_encoder.py
    │   ├── test_bev_encoder.py
    │   ├── test_frustum_sampler.py
    │   ├── test_bev_token_projector.py
    │   ├── test_perceiver_ca.py
    │   ├── test_cross_view_exchange.py
    │   ├── test_pose_mlp.py
    │   ├── test_bev_depth_head.py
    │   ├── test_flow_match_loss.py
    │   ├── test_depth_bev_loss.py
    │   ├── test_view_graph_loss.py
    │   └── test_freeze_policy.py
    ├── integration/
    │   ├── test_wan_bev_decoder_forward.py
    │   ├── test_training_step_synthetic.py
    │   ├── test_training_step_real_data.py
    │   ├── test_checkpoint_roundtrip.py
    │   └── test_inference_teacher.py
    └── smoke/
        └── test_smoke_100_steps.py
```

## 2. External Dependencies

### Python packages (add to `requirements_bev_wan.txt`)

```txt
# Core ML
torch>=2.4.0
torchvision
xformers

# Wan2.1 + diffusers
diffusers>=0.32.0          # has WanTransformer3DModel
transformers>=4.47.0
accelerate>=1.0.0

# umT5
sentencepiece>=0.2.0
protobuf

# Video / geometry
decord
av
einops
omegaconf

# Testing
pytest
pytest-xdist

# Optional: FSDP helpers
# torch.distributed.fsdp is in core PyTorch 2.4+
```

### Downloadable checkpoints

```
checkpoints/Wan2.1-T2V-14B/
  ├── diffusion_pytorch_model.safetensors    # ~28 GB
  ├── Wan2.1_VAE.pth                          # ~0.4 GB
  ├── models_t5_umt5-xxl-enc-bf16.pth         # ~11 GB
  ├── tokenizer/
  └── config.json
```

Source: Wan-Video Hugging Face repos (or official release).

## 3. Re-use From Existing TrajectoryCrafter Repo

We **reuse** the following from the existing `training/` directory via careful imports. Do NOT copy these files.

| External path | Used for |
|---|---|
| `training/rig_parquet.py` | UUID discovery, calibration parquet loading |
| `training/geometry_rig.py` | `_raw_camera_intrinsics`, `_scaled_intrinsics`, `_sensor_to_vehicle`, `select_aligned_frame_triplets`, `read_video_clip` |
| `training/camera_ids.py` | `camera_name_to_id` |

Import as:

```python
# bev_wan/data/rig_parquet.py (thin wrapper, not re-implementing)
from training.rig_parquet import discover_uuid_dirs, build_stage1_metadata, ...
```

The 6-camera-specific metadata building can extend this with a `build_6cam_metadata(uuid_dir)` function.

## 4. Config System

All configs use Python dataclasses (not YAML magic) for type safety:

```python
# bev_wan/configs/default.py

from dataclasses import dataclass, field
from pathlib import Path

@dataclass
class DataConfig:
    data_root: Path
    uuid_allowlist_json: Path | None = None
    lidar_bev_cache_root: Path = None
    camera_lidar_depth_cache_root: Path = None
    text_emb_cache_root: Path = None
    clip_length: int = 8
    output_size: tuple[int, int] = (384, 672)
    max_items: int | None = None
    num_workers: int = 4

@dataclass
class ModelConfig:
    wan_transformer_path: Path = Path("checkpoints/Wan2.1-T2V-14B")
    wan_vae_path: Path = Path("checkpoints/Wan2.1-T2V-14B/Wan2.1_VAE.pth")
    umt5_path: Path = Path("checkpoints/Wan2.1-T2V-14B/models_t5_umt5-xxl-enc-bf16.pth")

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
```

## 5. Entrypoints

### Main training entry

```bash
# from BEV_WAN/ root
python -m bev_wan.training.train \
    --config bev_wan/configs/wan14b_384x672.yaml \
    --output-dir runs/bev_wan_v1 \
    --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
    --num-steps 40000
```

Launches via torchrun:

```bash
torchrun --nnodes=2 --nproc_per_node=8 \
    --rdzv_backend=c10d --rdzv_endpoint=$MASTER_ADDR:29500 \
    -m bev_wan.training.train ...
```

### Inference entry

```bash
python -m bev_wan.inference.batch_infer \
    --checkpoint runs/bev_wan_v1/checkpoints/step_020000.pt \
    --uuid-list path/to/eval_uuids.json \
    --output-dir runs/bev_wan_v1/eval \
    --num-inference-steps 50
```

### Cache building

```bash
# LiDAR BEV GT (for L_depth)
python -m bev_wan.scripts.build_lidar_bev_cache \
    --data-root ... --cache-root ... --bev-range 50 --bev-resolution 0.5

# Per-camera LiDAR depth (for BEV encoder LSS input)
python -m bev_wan.scripts.build_camera_lidar_depth_cache \
    --data-root ... --cache-root ... --height 384 --width 672

# Precomputed text embeddings
python -m bev_wan.scripts.precompute_text_emb \
    --umt5-path checkpoints/.../umt5.pth --out text_cache/
```

## 6. Coding Conventions

- **Type hints**: required on all public function signatures.
- **Docstrings**: one-line for trivial, multi-line with `Args/Returns/Shapes` for non-trivial.
- **Shape comments**: next to tensor operations, in `(d1, d2, ...)` notation.
- **No implicit device transfers**: `.to(device)` is explicit; silent CPU↔GPU copies are bugs.
- **Einops**: prefer `einops.rearrange` over manual `.permute() + .reshape()` for readability.
- **Assertions**: at module boundaries, assert shapes / dtypes / finite-ness. These can be disabled in production via `__debug__`.
- **Logging**: use Python `logging` not `print` in any library code.
- **Tests colocated under `tests/`**: mirror the `bev_wan/` structure so imports are clear.
