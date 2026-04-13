from __future__ import annotations

import torch


class FlowMatchScheduler:
    def __init__(self, shift: float = 5.0) -> None:
        self.shift = float(shift)

    def sigmas_for(self, timesteps: torch.Tensor) -> torch.Tensor:
        timesteps = timesteps.float().clamp(0.0, 1.0)
        shift = torch.tensor(self.shift, device=timesteps.device, dtype=timesteps.dtype)
        return (shift * timesteps) / (1.0 + (shift - 1.0) * timesteps)
