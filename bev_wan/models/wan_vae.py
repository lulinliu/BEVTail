from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch
import torch.nn as nn


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_wan_on_path() -> None:
    wan_root = _repo_root() / "Wan2.1"
    wan_root_str = str(wan_root)
    if wan_root_str not in sys.path:
        sys.path.insert(0, wan_root_str)


def _import_wan_symbol(module_name: str, symbol_name: str):
    _ensure_wan_on_path()
    original_current_device = torch.cuda.current_device
    if not torch.cuda.is_available():
        torch.cuda.current_device = lambda: "cpu"  # type: ignore[assignment]
    try:
        module = importlib.import_module(module_name)
    finally:
        torch.cuda.current_device = original_current_device  # type: ignore[assignment]
    return getattr(module, symbol_name)


class WanVAEBridge(nn.Module):
    def __init__(
        self,
        vae_path: Path,
        dtype: torch.dtype = torch.bfloat16,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        WanVAE = _import_wan_symbol("wan.modules.vae", "WanVAE")

        self.device = torch.device(device)
        self.dtype = dtype
        self.backend = WanVAE(
            vae_pth=str(vae_path),
            dtype=dtype,
            device=str(self.device),
        )
        self.model = self.backend.model
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """Encode video batch `(N, 3, T, H, W)` in `[0, 1]` to scaled latents."""
        video = video.to(device=self.device, dtype=torch.float32)
        video = video.mul(2.0).sub(1.0)
        latents = self.backend.encode([sample for sample in video])
        return torch.stack(latents, dim=0)

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        """Decode scaled latents `(N, 16, T', H/8, W/8)` back to `[0, 1]` video."""
        latent = latent.to(device=self.device, dtype=torch.float32)
        videos = self.backend.decode([sample for sample in latent])
        video = torch.stack(videos, dim=0)
        return video.add(1.0).div(2.0).clamp_(0.0, 1.0)

    @torch.no_grad()
    def decode_chunked(self, latent: torch.Tensor, chunk_size: int = 2) -> torch.Tensor:
        chunks = []
        for start in range(0, latent.shape[2], chunk_size):
            end = min(start + chunk_size, latent.shape[2])
            chunks.append(self.decode(latent[:, :, start:end]))
        return torch.cat(chunks, dim=2)

    @torch.no_grad()
    def encode_framewise(self, video: torch.Tensor) -> torch.Tensor:
        n, c, t, h, w = video.shape
        frames = video.permute(0, 2, 1, 3, 4).reshape(n * t, c, 1, h, w)
        latents = self.encode(frames)
        latent_h, latent_w = latents.shape[-2:]
        return latents.reshape(n, t, 16, 1, latent_h, latent_w).squeeze(3).permute(0, 2, 1, 3, 4)
