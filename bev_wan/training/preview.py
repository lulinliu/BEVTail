from __future__ import annotations

from pathlib import Path

import torch


def maybe_save_preview(*, enabled: bool, output_dir: Path, step: int, videos: torch.Tensor | None = None) -> Path | None:
    if not enabled or videos is None:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    save_path = output_dir / f"step_{step:06d}.pt"
    torch.save(videos.detach().cpu(), save_path)
    return save_path
