from __future__ import annotations

import argparse
import json
import random
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from bev_wan.configs.default import DataConfig, LossScheduleConfig, ModelConfig, OptimConfig, RunConfig, TrainingConfig
from bev_wan.models.bev_depth_head import BEVDepthHead
from bev_wan.models.bev_encoder import BEVEncoder
from bev_wan.models.bev_token_projector import BEVTokenProjector
from bev_wan.models.frustum_sampler import FrustumSampler
from bev_wan.models.wan_backbone import load_wan_transformer
from bev_wan.models.wan_bev_decoder import WanBEVDecoder
from bev_wan.models.wan_vae import WanVAEBridge
from bev_wan.training.checkpoint import load_checkpoint, save_checkpoint
from bev_wan.training.collate import collate_6cam_wan
from bev_wan.training.dataset import SixCamBEVDataset
from bev_wan.training.distributed import (
    all_gather_floats,
    barrier,
    cleanup_distributed,
    distributed_world_info,
    grad_norm,
    is_main_process,
    setup_distributed,
    wrap_components_for_ddp,
)
from bev_wan.training.forward import training_step
from bev_wan.training.freeze import apply_freeze, verify_freeze
from bev_wan.training.optim import build_optimizer
from bev_wan.training.preview import maybe_save_preview
from bev_wan.training.schedulers import FlowMatchScheduler


def _default_config_dict() -> dict:
    repo_root = Path(__file__).resolve().parents[2]
    return {
        "data": {
            "data_root": None,
            "uuid_allowlist_json": None,
            "lidar_bev_cache_root": None,
            "camera_lidar_depth_cache_root": None,
            "text_emb_cache_root": None,
            "clip_length": 8,
            "output_size": [384, 672],
            "max_items": None,
            "num_workers": 4,
        },
        "model": {
            "wan_transformer_path": str(repo_root / "checkpoints" / "Wan2.1-T2V-14B"),
            "wan_vae_path": str(repo_root / "checkpoints" / "Wan2.1-T2V-14B" / "Wan2.1_VAE.pth"),
            "umt5_path": str(repo_root / "checkpoints" / "Wan2.1-T2V-14B" / "models_t5_umt5-xxl-enc-bf16.pth"),
            "wan_inner_dim": 5120,
            "wan_num_blocks": 40,
            "perceiver_insert_every": 2,
            "exchange_insert_at": [7, 15, 23, 31, 39],
            "bev_lss_channels": 64,
            "bev_backbone_channels": 128,
            "num_target_views": 5,
        },
        "optim": {
            "learning_rate": 5e-5,
            "weight_decay": 0.1,
            "betas": [0.9, 0.95],
            "grad_clip": 1.0,
            "warmup_steps": 500,
        },
        "loss_schedule": {
            "lambda_rgb": 1.0,
            "lambda_depth": 0.1,
            "lambda_graph_max": 0.1,
            "warmup_end": 3000,
            "ramp_end": 15000,
        },
        "run": {
            "output_dir": None,
            "num_steps": 40000,
            "save_every": 2000,
            "preview_every": 500,
            "batch_size": 1,
            "resume_from": None,
            "seed": 42,
        },
    }


def _coerce_path(value):
    if value in (None, ""):
        return None
    return Path(value)


def build_training_config(args: argparse.Namespace) -> TrainingConfig:
    merged = OmegaConf.create(_default_config_dict())
    if getattr(args, "config", None) is not None:
        merged = OmegaConf.merge(merged, OmegaConf.load(args.config))

    cli_overrides = {
        "data": {
            "data_root": str(args.data_root) if args.data_root is not None else None,
            "uuid_allowlist_json": str(args.uuid_allowlist_json) if args.uuid_allowlist_json is not None else None,
            "lidar_bev_cache_root": str(args.lidar_bev_cache_root) if args.lidar_bev_cache_root is not None else None,
            "camera_lidar_depth_cache_root": str(args.camera_lidar_depth_cache_root) if args.camera_lidar_depth_cache_root is not None else None,
            "text_emb_cache_root": str(args.text_emb_cache_root) if args.text_emb_cache_root is not None else None,
            "max_items": args.max_items,
            "num_workers": args.num_workers,
        },
        "optim": {
            "learning_rate": args.learning_rate,
        },
        "run": {
            "output_dir": str(args.output_dir) if args.output_dir is not None else None,
            "num_steps": args.num_steps,
            "save_every": args.save_every,
            "preview_every": args.preview_every,
            "batch_size": args.batch_size,
            "resume_from": str(args.resume_from) if args.resume_from is not None else None,
            "seed": args.seed,
        },
    }
    for section, values in cli_overrides.items():
        for key, value in values.items():
            if value is not None:
                merged[section][key] = value

    if merged.data.data_root is None:
        raise ValueError("training config requires data.data_root or --data-root")
    if merged.data.text_emb_cache_root is None:
        raise ValueError("training config requires data.text_emb_cache_root or --text-emb-cache-root")
    if merged.run.output_dir is None:
        raise ValueError("training config requires run.output_dir or --output-dir")

    return TrainingConfig(
        data=DataConfig(
            data_root=Path(merged.data.data_root),
            uuid_allowlist_json=_coerce_path(merged.data.uuid_allowlist_json),
            lidar_bev_cache_root=_coerce_path(merged.data.lidar_bev_cache_root),
            camera_lidar_depth_cache_root=_coerce_path(merged.data.camera_lidar_depth_cache_root),
            text_emb_cache_root=Path(merged.data.text_emb_cache_root),
            clip_length=int(merged.data.clip_length),
            output_size=tuple(int(v) for v in merged.data.output_size),
            max_items=None if merged.data.max_items is None else int(merged.data.max_items),
            num_workers=int(merged.data.num_workers),
        ),
        model=ModelConfig(
            wan_transformer_path=Path(merged.model.wan_transformer_path),
            wan_vae_path=Path(merged.model.wan_vae_path),
            umt5_path=Path(merged.model.umt5_path),
            wan_inner_dim=int(merged.model.wan_inner_dim),
            wan_num_blocks=int(merged.model.wan_num_blocks),
            perceiver_insert_every=int(merged.model.perceiver_insert_every),
            exchange_insert_at=tuple(int(v) for v in merged.model.exchange_insert_at),
            bev_lss_channels=int(merged.model.bev_lss_channels),
            bev_backbone_channels=int(merged.model.bev_backbone_channels),
            num_target_views=int(merged.model.num_target_views),
        ),
        optim=OptimConfig(
            learning_rate=float(merged.optim.learning_rate),
            weight_decay=float(merged.optim.weight_decay),
            betas=tuple(float(v) for v in merged.optim.betas),
            grad_clip=float(merged.optim.grad_clip),
            warmup_steps=int(merged.optim.warmup_steps),
        ),
        loss_schedule=LossScheduleConfig(
            lambda_rgb=float(merged.loss_schedule.lambda_rgb),
            lambda_depth=float(merged.loss_schedule.lambda_depth),
            lambda_graph_max=float(merged.loss_schedule.lambda_graph_max),
            warmup_end=int(merged.loss_schedule.warmup_end),
            ramp_end=int(merged.loss_schedule.ramp_end),
        ),
        run=RunConfig(
            output_dir=Path(merged.run.output_dir),
            num_steps=int(merged.run.num_steps),
            save_every=int(merged.run.save_every),
            preview_every=int(merged.run.preview_every),
            batch_size=int(merged.run.batch_size),
            resume_from=_coerce_path(merged.run.resume_from),
            seed=int(merged.run.seed),
        ),
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_dataset(config: DataConfig):
    return SixCamBEVDataset(config=config)


def build_dataloader(
    dataset,
    *,
    batch_size: int,
    num_workers: int,
    collate_fn,
    distributed: bool,
):
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=False) if distributed else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=collate_fn,
    )


def build_components(config: TrainingConfig, device: torch.device):
    wan_transformer = load_wan_transformer(
        config.model.wan_transformer_path,
        dtype=torch.bfloat16,
        device=device,
    )
    wan_vae = WanVAEBridge(
        config.model.wan_vae_path,
        dtype=torch.bfloat16,
        device=device,
    )
    bev_encoder = BEVEncoder(
        in_channels=16,
        lss_channels=config.model.bev_lss_channels,
        backbone_channels=config.model.bev_backbone_channels,
    ).to(device)
    bev_depth_head = BEVDepthHead(
        in_channels=config.model.bev_backbone_channels,
        mode="height",
    ).to(device)
    frustum_sampler = FrustumSampler(bev_channels=config.model.bev_backbone_channels).to(device)
    bev_projector = BEVTokenProjector(
        in_dim=config.model.bev_backbone_channels,
        out_dim=config.model.wan_inner_dim,
    ).to(device)
    num_perceiver_blocks = len(range(config.model.perceiver_insert_every - 1, config.model.wan_num_blocks, config.model.perceiver_insert_every))
    wan_bev_decoder = WanBEVDecoder(
        wan_transformer=wan_transformer,
        num_perceiver_blocks=num_perceiver_blocks,
        num_exchange_blocks=len(config.model.exchange_insert_at),
        perceiver_insert_every=config.model.perceiver_insert_every,
        exchange_insert_at=config.model.exchange_insert_at,
    ).to(device)
    if device.type == "cuda":
        bev_encoder.to(dtype=torch.bfloat16)
        bev_depth_head.to(dtype=torch.bfloat16)
        frustum_sampler.to(dtype=torch.bfloat16)
        bev_projector.to(dtype=torch.bfloat16)
        wan_bev_decoder.to(dtype=torch.bfloat16)
        wan_bev_decoder.enable_gradient_checkpointing()

    components = SimpleNamespace(
        device=device,
        wan_transformer=wan_transformer,
        wan_vae=wan_vae,
        bev_encoder=bev_encoder,
        bev_depth_head=bev_depth_head,
        frustum_sampler=frustum_sampler,
        bev_projector=bev_projector,
        wan_bev_decoder=wan_bev_decoder,
    )
    apply_freeze(components)
    verify_freeze(components)
    return components


def _loss_weights(loss_schedule: LossScheduleConfig, step: int) -> dict[str, float]:
    del step
    return {
        "rgb": float(loss_schedule.lambda_rgb),
        "depth": float(loss_schedule.lambda_depth),
        "graph": float(loss_schedule.lambda_graph_max),
    }


def _trainable_parameters(components) -> list[torch.nn.Parameter]:
    params: list[torch.nn.Parameter] = []
    seen: set[int] = set()
    for name in ("wan_bev_decoder", "bev_encoder", "bev_depth_head", "frustum_sampler", "bev_projector"):
        module = getattr(components, name, None)
        module = getattr(module, "module", module)
        if module is None:
            continue
        for parameter in module.parameters():
            if not parameter.requires_grad:
                continue
            identifier = id(parameter)
            if identifier in seen:
                continue
            seen.add(identifier)
            params.append(parameter)
    return params


def _write_log(log_path: Path, payload: dict) -> None:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def _verify_checkpoint_reload(save_path: Path, components) -> int:
    return load_checkpoint(save_path, components, optimizer=None)


def _run_ddp_grad_sync_probe(batch, components, scheduler, loss_weights, optimizer, device: torch.device) -> dict[str, list[float]]:
    optimizer.zero_grad(set_to_none=True)
    decoder = getattr(components, "wan_bev_decoder", None)
    no_sync = getattr(decoder, "no_sync", None)

    if no_sync is None:
        loss_dict = training_step(batch, components, scheduler, loss_weights)
        loss_dict["loss"].backward()
        local_norm = grad_norm(_trainable_parameters(components))
        optimizer.zero_grad(set_to_none=True)
        return {
            "local_grad_norms": [local_norm],
            "synced_grad_norms": [local_norm],
        }

    with no_sync():
        local_loss = training_step(batch, components, scheduler, loss_weights)
        local_loss["loss"].backward()
    local_norm = grad_norm(_trainable_parameters(components))

    optimizer.zero_grad(set_to_none=True)
    synced_loss = training_step(batch, components, scheduler, loss_weights)
    synced_loss["loss"].backward()
    synced_norm = grad_norm(_trainable_parameters(components))

    gathered_local = all_gather_floats(local_norm, device)
    gathered_synced = all_gather_floats(synced_norm, device)
    optimizer.zero_grad(set_to_none=True)
    return {
        "local_grad_norms": gathered_local,
        "synced_grad_norms": gathered_synced,
    }


def run_training(
    config: TrainingConfig,
    *,
    device: torch.device | None = None,
    num_workers: int | None = None,
    collate_fn=collate_6cam_wan,
):
    rank, local_rank, world_size = setup_distributed()
    distributed = world_size > 1

    if device is None:
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")

    _set_seed(int(config.run.seed) + rank)

    output_dir = Path(config.run.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_log.jsonl"

    dataset = build_dataset(config.data)
    dataloader = build_dataloader(
        dataset,
        batch_size=config.run.batch_size,
        num_workers=config.data.num_workers if num_workers is None else num_workers,
        collate_fn=collate_fn,
        distributed=distributed,
    )
    if len(dataloader) == 0:
        raise ValueError("empty dataloader")
    sampler = getattr(dataloader, "sampler", None)

    components = build_components(config, device)
    components = wrap_components_for_ddp(components, device)
    optimizer, lr_scheduler = build_optimizer(
        components,
        learning_rate=config.optim.learning_rate,
        weight_decay=config.optim.weight_decay,
        betas=config.optim.betas,
        warmup_steps=config.optim.warmup_steps,
    )
    scheduler = FlowMatchScheduler(shift=5.0)

    start_step = 0
    if config.run.resume_from is not None:
        start_step = load_checkpoint(config.run.resume_from, components, optimizer=optimizer)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    data_iter = cycle(dataloader)
    ddp_probe = None

    try:
        for step in range(start_step + 1, config.run.num_steps + 1):
            if sampler is not None and hasattr(sampler, "set_epoch"):
                sampler.set_epoch(step)
            batch = next(data_iter)
            loss_weights = _loss_weights(config.loss_schedule, step)

            if distributed and step == start_step + 1:
                ddp_probe = _run_ddp_grad_sync_probe(batch, components, scheduler, loss_weights, optimizer, device)

            optimizer.zero_grad(set_to_none=True)
            loss_dict = training_step(batch, components, scheduler, loss_weights)
            if not torch.isfinite(loss_dict["loss"]):
                raise RuntimeError(f"non-finite loss at step {step}: {loss_dict['loss'].item()}")
            loss_dict["loss"].backward()
            trainable_parameters = _trainable_parameters(components)
            grad_norm_value = float(clip_grad_norm_(trainable_parameters, config.optim.grad_clip).item())
            optimizer.step()
            lr_scheduler.step()

            memory_gb = 0.0
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                memory_gb = torch.cuda.max_memory_allocated(device) / float(1024 ** 3)

            if is_main_process():
                entry = {
                    "step": step,
                    "loss": float(loss_dict["loss"].detach().cpu().item()),
                    "loss_rgb": float(loss_dict["loss_rgb"].cpu().item()),
                    "loss_depth": float(loss_dict["loss_depth"].cpu().item()),
                    "loss_graph": float(loss_dict["loss_graph"].cpu().item()),
                    "lr": float(optimizer.param_groups[0]["lr"]),
                    "grad_norm": grad_norm_value,
                    "memory_gb": memory_gb,
                    "world_size": world_size,
                }
                if ddp_probe is not None and step == start_step + 1:
                    entry["ddp_probe"] = ddp_probe
                _write_log(log_path, entry)

            if step % config.run.save_every == 0 or step == config.run.num_steps:
                barrier()
                if is_main_process():
                    save_path = save_checkpoint(components, optimizer, step=step, output_dir=output_dir)
                    _verify_checkpoint_reload(save_path, components)
                barrier()

            if config.run.preview_every > 0 and step % config.run.preview_every == 0:
                if is_main_process():
                    maybe_save_preview(
                        enabled=True,
                        output_dir=output_dir / "previews",
                        step=step,
                        videos=batch["target_frames"],
                    )
    finally:
        barrier()
        if distributed:
            cleanup_distributed()

    return {
        "output_dir": str(output_dir),
        "rank": rank,
        "world_size": world_size,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run BEV_WAN training.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--text-emb-cache-root", type=Path, default=None)
    parser.add_argument("--lidar-bev-cache-root", type=Path, default=None)
    parser.add_argument("--camera-lidar-depth-cache-root", type=Path, default=None)
    parser.add_argument("--uuid-allowlist-json", type=Path, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--preview-every", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = build_training_config(args)
    device = torch.device(args.device) if args.device is not None else None
    run_training(config, device=device, num_workers=args.num_workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
