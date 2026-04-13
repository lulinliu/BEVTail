from __future__ import annotations

from collections.abc import Iterable

import torch


def _unique_trainable_params(modules: Iterable[object]) -> list[torch.nn.Parameter]:
    seen: set[int] = set()
    params: list[torch.nn.Parameter] = []
    for module in modules:
        if module is None or not hasattr(module, "parameters"):
            continue
        for parameter in module.parameters():
            if not parameter.requires_grad:
                continue
            parameter_id = id(parameter)
            if parameter_id in seen:
                continue
            seen.add(parameter_id)
            params.append(parameter)
    return params


def build_optimizer(
    components,
    learning_rate: float = 5e-5,
    weight_decay: float = 0.1,
    betas: tuple[float, float] = (0.9, 0.95),
    warmup_steps: int = 500,
):
    params = _unique_trainable_params(
        [
            getattr(components, "wan_bev_decoder", None),
            getattr(components, "bev_encoder", None),
            getattr(components, "bev_depth_head", None),
            getattr(components, "frustum_sampler", None),
            getattr(components, "bev_projector", None),
        ]
    )
    optimizer = torch.optim.AdamW(
        params,
        lr=learning_rate,
        weight_decay=weight_decay,
        betas=betas,
    )
    if warmup_steps <= 0:
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    else:
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lambda step: min(float(step + 1) / float(warmup_steps), 1.0),
        )
    return optimizer, scheduler
