from __future__ import annotations

from pathlib import Path

import torch


TRAINABLE_MODULE_NAMES = (
    "wan_bev_decoder",
    "bev_encoder",
    "bev_depth_head",
    "frustum_sampler",
    "bev_projector",
)


def _unwrap_module(module):
    return getattr(module, "module", module)


def _module_state_for_save(name: str, module) -> dict[str, torch.Tensor]:
    module = _unwrap_module(module)
    state = module.state_dict()
    if name != "wan_bev_decoder":
        return state
    return {key: value for key, value in state.items() if not key.startswith("wan.")}


def save_checkpoint(components, optimizer, step: int, output_dir: Path | str) -> Path:
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    save_path = checkpoint_dir / f"step_{step:06d}.pt"
    payload = {
        "step": int(step),
        "modules": {
            name: _module_state_for_save(name, getattr(components, name))
            for name in TRAINABLE_MODULE_NAMES
            if hasattr(components, name)
        },
        "optimizer": optimizer.state_dict(),
    }
    torch.save(payload, save_path)
    return save_path


def load_checkpoint(checkpoint_path: Path | str, components, optimizer=None) -> int:
    checkpoint = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=False)
    for name, state_dict in checkpoint.get("modules", {}).items():
        if not hasattr(components, name):
            continue
        _unwrap_module(getattr(components, name)).load_state_dict(state_dict, strict=False)
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
    return int(checkpoint["step"])
