from __future__ import annotations

import os

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel


TRAINABLE_MODULE_NAMES = (
    "wan_bev_decoder",
    "bev_encoder",
    "bev_depth_head",
    "frustum_sampler",
    "bev_projector",
)


def distributed_world_info() -> tuple[int, int, int]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    return rank, local_rank, world_size


def setup_distributed() -> tuple[int, int, int]:
    rank, local_rank, world_size = distributed_world_info()
    if world_size > 1 and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    return rank, local_rank, world_size


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main_process() -> bool:
    rank, _, _ = distributed_world_info()
    return rank == 0


def barrier() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def wrap_components_for_ddp(components, device: torch.device):
    if device.type != "cuda":
        return components
    _, local_rank, world_size = distributed_world_info()
    if world_size <= 1:
        return components

    for name in TRAINABLE_MODULE_NAMES:
        module = getattr(components, name, None)
        if module is None or isinstance(module, DistributedDataParallel):
            continue
        if not any(parameter.requires_grad for parameter in module.parameters()):
            continue
        wrapped = DistributedDataParallel(
            module,
            device_ids=[local_rank],
            output_device=local_rank,
            broadcast_buffers=False,
            find_unused_parameters=False,
        )
        setattr(components, name, wrapped)
    return components


def grad_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is None:
            continue
        total += float(parameter.grad.detach().float().pow(2).sum().item())
    return total ** 0.5


def all_gather_floats(value: float, device: torch.device) -> list[float]:
    _, _, world_size = distributed_world_info()
    if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
        return [value]
    tensor = torch.tensor([value], device=device, dtype=torch.float32)
    gathered = [torch.zeros_like(tensor) for _ in range(world_size)]
    dist.all_gather(gathered, tensor)
    return [float(item.item()) for item in gathered]
