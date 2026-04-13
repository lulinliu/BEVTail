from __future__ import annotations

from pathlib import Path

import torch

from .test_training_step_synthetic import build_test_components


def _run_step(batch, components, optimizer, scheduler, seed: int) -> float:
    from bev_wan.training.forward import training_step

    torch.manual_seed(seed)
    optimizer.zero_grad(set_to_none=True)
    loss_dict = training_step(
        batch,
        components,
        scheduler,
        {"rgb": 1.0, "depth": 0.1, "graph": 0.0},
    )
    loss_dict["loss"].backward()
    optimizer.step()
    return float(loss_dict["loss"].item())


def test_checkpoint_save_load_resume(tmp_path: Path, synthetic_batch, device):
    from bev_wan.training.checkpoint import load_checkpoint, save_checkpoint
    from bev_wan.training.optim import build_optimizer
    from bev_wan.training.schedulers import FlowMatchScheduler

    scheduler = FlowMatchScheduler(shift=5.0)

    components_a = build_test_components(device)
    optimizer_a, _ = build_optimizer(components_a, learning_rate=1e-2, warmup_steps=1)
    for step_seed in range(5):
        _run_step(synthetic_batch, components_a, optimizer_a, scheduler, step_seed)
    save_path = save_checkpoint(components_a, optimizer_a, step=5, output_dir=tmp_path)
    losses_a = [
        _run_step(synthetic_batch, components_a, optimizer_a, scheduler, step_seed)
        for step_seed in range(5, 10)
    ]

    components_b = build_test_components(device)
    optimizer_b, _ = build_optimizer(components_b, learning_rate=1e-2, warmup_steps=1)
    loaded_step = load_checkpoint(save_path, components_b, optimizer_b)
    assert loaded_step == 5
    losses_b = [
        _run_step(synthetic_batch, components_b, optimizer_b, scheduler, step_seed)
        for step_seed in range(5, 10)
    ]

    for loss_a, loss_b in zip(losses_a, losses_b):
        assert abs(loss_a - loss_b) < 1e-4
