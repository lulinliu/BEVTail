from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Frozen linear layer plus additive low-rank adaptation."""

    def __init__(self, base: nn.Linear, rank: int = 32, alpha: int = 16) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"rank must be positive, got {rank}")

        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)

        for parameter in self.base.parameters():
            parameter.requires_grad = False

        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features, device=base.weight.device, dtype=base.weight.dtype))
        self.lora_B = nn.Parameter(torch.empty(base.out_features, self.rank, device=base.weight.device, dtype=base.weight.dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora_out = F.linear(F.linear(x, self.lora_A), self.lora_B)
        return base_out + (self.scale * lora_out)


def _replace_module(root: nn.Module, module_name: str, new_module: nn.Module) -> None:
    parts = module_name.split(".")
    parent = root
    for part in parts[:-1]:
        parent = getattr(parent, part)
    setattr(parent, parts[-1], new_module)


def inject_lora_into_wan(
    wan_transformer: nn.Module,
    rank: int = 32,
    alpha: int = 16,
    target_substrings: tuple[str, ...] = ("self_attn.q", "self_attn.k", "self_attn.v", "self_attn.o"),
) -> list[nn.Parameter]:
    matches: list[tuple[str, nn.Linear]] = []
    for name, module in list(wan_transformer.named_modules()):
        if isinstance(module, nn.Linear) and any(target in name for target in target_substrings):
            matches.append((name, module))

    if not matches:
        raise ValueError(f"no Wan self-attention linear layers matched {target_substrings!r}")

    for parameter in wan_transformer.parameters():
        parameter.requires_grad = False

    lora_params: list[nn.Parameter] = []
    for name, module in matches:
        wrapped = LoRALinear(module, rank=rank, alpha=alpha)
        _replace_module(wan_transformer, name, wrapped)
        lora_params.extend([wrapped.lora_A, wrapped.lora_B])

    for name, parameter in wan_transformer.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            if not parameter.requires_grad:
                raise AssertionError(f"{name} should be trainable")
        elif parameter.requires_grad:
            raise AssertionError(f"{name} should remain frozen after LoRA injection")
    return lora_params
