from __future__ import annotations

import argparse
import json
import math
import random
from dataclasses import dataclass
from itertools import cycle
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
from omegaconf import OmegaConf
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from bev_wan.models.wan_backbone import load_wan_transformer
from bev_wan.models.wan_lora import LoRALinear
from bev_wan.models.wan_multiview_decoder import WanMultiViewDecoder
from bev_wan.models.wan_vae import WanVAEBridge
from bev_wan.training.dataset_multiview import MultiViewDataConfig, SixCamMultiViewDataset, collate_6cam_multiview
from bev_wan.training.distributed import (
    all_gather_floats,
    barrier,
    cleanup_distributed,
    distributed_world_info,
    grad_norm,
    is_main_process,
    setup_distributed,
)
from bev_wan.training.forward_multiview import training_step_multiview
from bev_wan.training.schedulers import FlowMatchScheduler


class HybridOptimizer:
    """Optimizer facade for 8-bit new modules + fp32 LoRA."""

    def __init__(
        self,
        *,
        new_module_optimizer: torch.optim.Optimizer,
        lora_optimizer: torch.optim.Optimizer,
    ) -> None:
        self.new_module_optimizer = new_module_optimizer
        self.lora_optimizer = lora_optimizer

    @property
    def param_groups(self):
        return self.new_module_optimizer.param_groups + self.lora_optimizer.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.new_module_optimizer.zero_grad(set_to_none=set_to_none)
        self.lora_optimizer.zero_grad(set_to_none=set_to_none)

    def step(self) -> None:
        self.new_module_optimizer.step()
        self.lora_optimizer.step()

    def state_dict(self) -> dict:
        return {
            "new_module_optimizer": self.new_module_optimizer.state_dict(),
            "lora_optimizer": self.lora_optimizer.state_dict(),
        }

    def load_state_dict(self, state_dict: dict) -> None:
        self.new_module_optimizer.load_state_dict(state_dict["new_module_optimizer"])
        self.lora_optimizer.load_state_dict(state_dict["lora_optimizer"])


class HybridLRScheduler:
    def __init__(self, schedulers: list[torch.optim.lr_scheduler.LRScheduler]) -> None:
        self.schedulers = schedulers

    def step(self) -> None:
        for scheduler in self.schedulers:
            scheduler.step()

    def state_dict(self) -> dict:
        return {f"scheduler_{index}": scheduler.state_dict() for index, scheduler in enumerate(self.schedulers)}

    def load_state_dict(self, state_dict: dict) -> None:
        for index, scheduler in enumerate(self.schedulers):
            key = f"scheduler_{index}"
            if key in state_dict:
                scheduler.load_state_dict(state_dict[key])


@dataclass
class MultiViewModelConfig:
    wan_transformer_path: Path
    wan_vae_path: Path
    umt5_path: Path
    wan_inner_dim: int = 5120
    wan_num_blocks: int = 40
    num_views: int = 6
    num_target_views: int = 5
    cross_view_insert_at: tuple[int, ...] = WanMultiViewDecoder.CROSS_VIEW_INSERT_AT
    visibility_head_after_block: int = WanMultiViewDecoder.VISIBILITY_HEAD_AFTER_BLOCK
    lora_rank: int = WanMultiViewDecoder.LORA_RANK
    lora_alpha: int = WanMultiViewDecoder.LORA_ALPHA
    activation_cpu_offload: bool = False


@dataclass
class MultiViewOptimConfig:
    lr_new: float = 1.0e-4
    lr_lora: float = 2.0e-5
    wd_new: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    grad_clip: float = 1.0
    warmup_steps: int = 2000
    total_steps: int = 40000
    min_lr_ratio: float = 0.1


@dataclass
class MultiViewLossScheduleConfig:
    lambda_flow: float = 1.0
    lambda_vis: float = 0.0
    lambda_depth: float = 0.0
    warmup_end: int = 0
    ramp_end: int = 0


@dataclass
class MultiViewRunConfig:
    output_dir: Path
    num_steps: int = 40000
    save_every: int = 2000
    preview_every: int = 0
    batch_size: int = 1
    resume_from: Path | None = None
    seed: int = 42


@dataclass
class MultiViewTrainingConfig:
    data: MultiViewDataConfig
    model: MultiViewModelConfig
    optim: MultiViewOptimConfig
    loss_schedule: MultiViewLossScheduleConfig
    run: MultiViewRunConfig


def _default_config_dict() -> dict:
    repo_root = Path(__file__).resolve().parents[2]
    return {
        "data": {
            "data_root": str(repo_root / "physical_ai_av_uuid_chunk_0001_384x672"),
            "text_emb_cache_root": str(repo_root / "text_cache"),
            "uuid_allowlist_json": None,
            "clip_length": 81,
            "output_size": [384, 672],
            "target_fps": 16,
            "clip_anchor_seconds": 10.0,
            "clip_jitter_seconds": 2.0,
            "max_items": None,
            "num_workers": 0,
        },
        "model": {
            "wan_transformer_path": str(repo_root / "checkpoints" / "Wan2.1-T2V-14B"),
            "wan_vae_path": str(repo_root / "checkpoints" / "Wan2.1-T2V-14B" / "Wan2.1_VAE.pth"),
            "umt5_path": str(repo_root / "checkpoints" / "Wan2.1-T2V-14B" / "models_t5_umt5-xxl-enc-bf16.pth"),
            "wan_inner_dim": 5120,
            "wan_num_blocks": 40,
            "num_views": 6,
            "num_target_views": 5,
            "cross_view_insert_at": list(WanMultiViewDecoder.CROSS_VIEW_INSERT_AT),
            "visibility_head_after_block": WanMultiViewDecoder.VISIBILITY_HEAD_AFTER_BLOCK,
            "lora_rank": WanMultiViewDecoder.LORA_RANK,
            "lora_alpha": WanMultiViewDecoder.LORA_ALPHA,
            "activation_cpu_offload": False,
        },
        "optim": {
            "lr_new": 1.0e-4,
            "lr_lora": 2.0e-5,
            "wd_new": 0.1,
            "betas": [0.9, 0.95],
            "grad_clip": 1.0,
            "warmup_steps": 2000,
            "total_steps": 40000,
            "min_lr_ratio": 0.1,
        },
        "loss_schedule": {
            "lambda_flow": 1.0,
            "lambda_vis": 0.0,
            "lambda_depth": 0.0,
            "warmup_end": 0,
            "ramp_end": 0,
        },
        "run": {
            "output_dir": None,
            "num_steps": 40000,
            "save_every": 2000,
            "preview_every": 0,
            "batch_size": 1,
            "resume_from": None,
            "seed": 42,
        },
    }


def _coerce_path(value):
    if value in (None, ""):
        return None
    return Path(value)


def build_training_config(args: argparse.Namespace) -> MultiViewTrainingConfig:
    merged = OmegaConf.create(_default_config_dict())
    if getattr(args, "config", None) is not None:
        merged = OmegaConf.merge(merged, OmegaConf.load(args.config))

    cli_overrides = {
        "data": {
            "data_root": str(args.data_root) if args.data_root is not None else None,
            "text_emb_cache_root": str(args.text_emb_cache_root) if args.text_emb_cache_root is not None else None,
            "uuid_allowlist_json": str(args.uuid_allowlist_json) if args.uuid_allowlist_json is not None else None,
            "max_items": args.max_items,
            "num_workers": args.num_workers,
        },
        "model": {
            "activation_cpu_offload": args.activation_cpu_offload,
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

    if merged.run.output_dir is None:
        raise ValueError("training config requires run.output_dir or --output-dir")

    return MultiViewTrainingConfig(
        data=MultiViewDataConfig(
            data_root=Path(merged.data.data_root),
            text_emb_cache_root=Path(merged.data.text_emb_cache_root),
            uuid_allowlist_json=_coerce_path(merged.data.uuid_allowlist_json),
            clip_length=int(merged.data.clip_length),
            output_size=tuple(int(v) for v in merged.data.output_size),
            target_fps=int(merged.data.target_fps),
            clip_anchor_seconds=float(merged.data.clip_anchor_seconds),
            clip_jitter_seconds=float(merged.data.clip_jitter_seconds),
            max_items=None if merged.data.max_items is None else int(merged.data.max_items),
            num_workers=int(merged.data.num_workers),
        ),
        model=MultiViewModelConfig(
            wan_transformer_path=Path(merged.model.wan_transformer_path),
            wan_vae_path=Path(merged.model.wan_vae_path),
            umt5_path=Path(merged.model.umt5_path),
            wan_inner_dim=int(merged.model.wan_inner_dim),
            wan_num_blocks=int(merged.model.wan_num_blocks),
            num_views=int(merged.model.num_views),
            num_target_views=int(merged.model.num_target_views),
            cross_view_insert_at=tuple(int(v) for v in merged.model.cross_view_insert_at),
            visibility_head_after_block=int(merged.model.visibility_head_after_block),
            lora_rank=int(merged.model.lora_rank),
            lora_alpha=int(merged.model.lora_alpha),
            activation_cpu_offload=bool(merged.model.activation_cpu_offload),
        ),
        optim=MultiViewOptimConfig(
            lr_new=float(merged.optim.lr_new),
            lr_lora=float(merged.optim.lr_lora),
            wd_new=float(merged.optim.wd_new),
            betas=tuple(float(v) for v in merged.optim.betas),
            grad_clip=float(merged.optim.grad_clip),
            warmup_steps=int(merged.optim.warmup_steps),
            total_steps=int(merged.optim.total_steps),
            min_lr_ratio=float(merged.optim.min_lr_ratio),
        ),
        loss_schedule=MultiViewLossScheduleConfig(
            lambda_flow=float(merged.loss_schedule.lambda_flow),
            lambda_vis=float(merged.loss_schedule.lambda_vis),
            lambda_depth=float(merged.loss_schedule.lambda_depth),
            warmup_end=int(merged.loss_schedule.warmup_end),
            ramp_end=int(merged.loss_schedule.ramp_end),
        ),
        run=MultiViewRunConfig(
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


def _barrier(device: torch.device | None = None) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    if device is not None and device.type == "cuda" and device.index is not None:
        dist.barrier(device_ids=[device.index])
        return
    dist.barrier()


def build_dataset(config: MultiViewDataConfig):
    return SixCamMultiViewDataset(config=config)


def build_dataloader(dataset, *, batch_size: int, num_workers: int, distributed: bool):
    sampler = DistributedSampler(dataset, shuffle=True, drop_last=False) if distributed else None
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
        collate_fn=collate_6cam_multiview,
    )


def _verify_multiview_freeze(decoder: WanMultiViewDecoder) -> None:
    trainable_count = 0
    for name, parameter in decoder.wan.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            assert parameter.requires_grad, f"{name} should be trainable"
            trainable_count += parameter.numel()
        else:
            assert not parameter.requires_grad, f"{name} should stay frozen"

    for module_name in ("plucker_mlp", "cam_id_embed", "cross_view_blocks", "visibility_head"):
        module = getattr(decoder, module_name)
        assert any(parameter.requires_grad for parameter in module.parameters()), f"{module_name} should be trainable"
        trainable_count += sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)

    assert 0.5e9 <= trainable_count <= 1.0e9, f"unexpected trainable param count: {trainable_count}"


def build_components(config: MultiViewTrainingConfig, device: torch.device):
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
    wan_multiview_decoder = WanMultiViewDecoder(wan_transformer=wan_transformer, num_views=config.model.num_views).to(device)
    if device.type == "cuda":
        wan_multiview_decoder.to(dtype=torch.bfloat16)
        wan_multiview_decoder.enable_gradient_checkpointing()
        if config.model.activation_cpu_offload:
            wan_multiview_decoder.enable_activation_cpu_offload(pin_memory=True)
    _verify_multiview_freeze(wan_multiview_decoder)

    return SimpleNamespace(
        device=device,
        wan_transformer=wan_transformer,
        wan_vae=wan_vae,
        wan_multiview_decoder=wan_multiview_decoder,
    )


def wrap_multiview_for_ddp(components, device: torch.device):
    if device.type != "cuda":
        return components
    _, local_rank, world_size = distributed_world_info()
    if world_size <= 1:
        return components
    module = getattr(components, "wan_multiview_decoder", None)
    if module is None or isinstance(module, DistributedDataParallel):
        return components
    components.wan_multiview_decoder = DistributedDataParallel(
        module,
        device_ids=[local_rank],
        output_device=local_rank,
        broadcast_buffers=False,
        find_unused_parameters=True,
        gradient_as_bucket_view=True,
    )
    return components


def make_warmup_cosine(
    optimizer: torch.optim.Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float,
):
    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps <= warmup_steps:
            return 1.0
        progress = min(max((step + 1 - warmup_steps) / float(total_steps - warmup_steps), 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def build_multiview_optimizer(components, optim_cfg: MultiViewOptimConfig):
    import bitsandbytes as bnb

    decoder = getattr(components.wan_multiview_decoder, "module", components.wan_multiview_decoder)
    new_module_params = []
    lora_params = []
    for name, parameter in decoder.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("wan.") and ("lora_A" in name or "lora_B" in name):
            lora_params.append(parameter)
        else:
            new_module_params.append(parameter)

    new_module_optimizer = bnb.optim.AdamW8bit(
        [{"params": new_module_params, "lr": optim_cfg.lr_new, "weight_decay": optim_cfg.wd_new}],
        betas=tuple(optim_cfg.betas),
        eps=1e-8,
    )
    lora_optimizer = torch.optim.AdamW(
        [{"params": lora_params, "lr": optim_cfg.lr_lora, "weight_decay": 0.0}],
        betas=tuple(optim_cfg.betas),
        eps=1e-8,
    )
    optimizer = HybridOptimizer(
        new_module_optimizer=new_module_optimizer,
        lora_optimizer=lora_optimizer,
    )
    lr_scheduler = HybridLRScheduler(
        [
            make_warmup_cosine(
                new_module_optimizer,
                warmup_steps=optim_cfg.warmup_steps,
                total_steps=optim_cfg.total_steps,
                min_lr_ratio=optim_cfg.min_lr_ratio,
            ),
            make_warmup_cosine(
                lora_optimizer,
                warmup_steps=optim_cfg.warmup_steps,
                total_steps=optim_cfg.total_steps,
                min_lr_ratio=optim_cfg.min_lr_ratio,
            ),
        ]
    )
    return optimizer, lr_scheduler


def _trainable_parameters(components) -> list[torch.nn.Parameter]:
    decoder = getattr(components.wan_multiview_decoder, "module", components.wan_multiview_decoder)
    return [parameter for parameter in decoder.parameters() if parameter.requires_grad]


def _loss_weights(loss_schedule: MultiViewLossScheduleConfig, step: int) -> dict[str, float]:
    del step
    return {
        "flow": float(loss_schedule.lambda_flow),
        "vis": float(loss_schedule.lambda_vis),
        "depth": float(loss_schedule.lambda_depth),
    }


def _write_log(log_path: Path, payload: dict) -> None:
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload) + "\n")


def save_multiview_checkpoint(components, optimizer, step: int, output_dir: Path | str) -> Path:
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_path = checkpoint_dir / f"step_{step:06d}.pt"
    module = getattr(components.wan_multiview_decoder, "module", components.wan_multiview_decoder)
    payload = {
        "step": int(step),
        "modules": {"wan_multiview_decoder": module.state_dict()},
        "optimizer": optimizer.state_dict(),
    }
    torch.save(payload, save_path)
    return save_path


def load_multiview_checkpoint(checkpoint_path: Path | str, components, optimizer=None) -> int:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("modules", {}).get("wan_multiview_decoder")
    if state_dict is not None:
        module = getattr(components.wan_multiview_decoder, "module", components.wan_multiview_decoder)
        module.load_state_dict(state_dict, strict=False)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint["step"])


def _verify_checkpoint_reload(save_path: Path, components) -> int:
    return load_multiview_checkpoint(save_path, components, optimizer=None)


def _run_ddp_grad_sync_probe(batch, components, scheduler, loss_weights, optimizer, device: torch.device) -> dict[str, list[float]]:
    optimizer.zero_grad(set_to_none=True)
    decoder = getattr(components, "wan_multiview_decoder", None)
    no_sync = getattr(decoder, "no_sync", None)

    if no_sync is None:
        loss_dict = training_step_multiview(batch, components, scheduler, loss_weights)
        loss_dict["loss"].backward()
        local_norm = grad_norm(_trainable_parameters(components))
        optimizer.zero_grad(set_to_none=True)
        return {"local_grad_norms": [local_norm], "synced_grad_norms": [local_norm]}

    with no_sync():
        local_loss = training_step_multiview(batch, components, scheduler, loss_weights)
        local_loss["loss"].backward()
    local_norm = grad_norm(_trainable_parameters(components))

    optimizer.zero_grad(set_to_none=True)
    synced_loss = training_step_multiview(batch, components, scheduler, loss_weights)
    synced_loss["loss"].backward()
    synced_norm = grad_norm(_trainable_parameters(components))

    gathered_local = all_gather_floats(local_norm, device)
    gathered_synced = all_gather_floats(synced_norm, device)
    optimizer.zero_grad(set_to_none=True)
    return {"local_grad_norms": gathered_local, "synced_grad_norms": gathered_synced}


def run_training(config: MultiViewTrainingConfig, *, device: torch.device | None = None, num_workers: int | None = None):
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
    if is_main_process() and config.run.resume_from is None and log_path.exists():
        log_path.unlink()

    dataset = build_dataset(config.data)
    dataloader = build_dataloader(
        dataset,
        batch_size=config.run.batch_size,
        num_workers=config.data.num_workers if num_workers is None else num_workers,
        distributed=distributed,
    )
    if len(dataloader) == 0:
        raise ValueError("empty dataloader")
    sampler = getattr(dataloader, "sampler", None)

    components = build_components(config, device)
    components = wrap_multiview_for_ddp(components, device)
    optimizer, lr_scheduler = build_multiview_optimizer(components, config.optim)
    scheduler = FlowMatchScheduler(shift=5.0)

    start_step = 0
    if config.run.resume_from is not None:
        start_step = load_multiview_checkpoint(config.run.resume_from, components, optimizer=optimizer)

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
            loss_dict = training_step_multiview(batch, components, scheduler, loss_weights)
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
                    "loss_flow": float(loss_dict["loss_flow"].cpu().item()),
                    "loss_vis": float(loss_dict["loss_vis"].cpu().item()),
                    "loss_depth": float(loss_dict["loss_depth"].cpu().item()),
                    "lr_new": float(optimizer.param_groups[0]["lr"]),
                    "lr_lora": float(optimizer.param_groups[1]["lr"]),
                    "grad_norm": grad_norm_value,
                    "memory_gb": memory_gb,
                    "world_size": world_size,
                }
                if ddp_probe is not None and step == start_step + 1:
                    entry["ddp_probe"] = ddp_probe
                _write_log(log_path, entry)

            if step % config.run.save_every == 0 or step == config.run.num_steps:
                _barrier(device)
                if is_main_process():
                    save_path = save_multiview_checkpoint(components, optimizer, step=step, output_dir=output_dir)
                    _verify_checkpoint_reload(save_path, components)
                _barrier(device)
    finally:
        _barrier(device)
        if distributed:
            cleanup_distributed()

    return {"output_dir": str(output_dir), "rank": rank, "world_size": world_size}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run BEV_WAN multiview implicit training.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--text-emb-cache-root", type=Path, default=None)
    parser.add_argument("--uuid-allowlist-json", type=Path, default=None)
    parser.add_argument("--num-steps", type=int, default=None)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--preview-every", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--activation-cpu-offload", action="store_true", default=None)
    parser.add_argument("--lidar-bev-cache-root", type=Path, default=None)
    parser.add_argument("--camera-lidar-depth-cache-root", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    config = build_training_config(args)
    device = torch.device(args.device) if args.device is not None else None
    run_training(config, device=device, num_workers=args.num_workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
