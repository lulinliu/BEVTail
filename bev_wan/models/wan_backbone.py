from __future__ import annotations

import importlib
import math
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Iterable

import torch
import torch.nn as nn


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _ensure_wan_on_path() -> None:
    wan_root = _repo_root() / "Wan2.1"
    wan_root_str = str(wan_root)
    if wan_root_str not in sys.path:
        sys.path.insert(0, wan_root_str)


def _import_wan_module(module_name: str):
    _ensure_wan_on_path()
    original_current_device = torch.cuda.current_device
    if not torch.cuda.is_available():
        torch.cuda.current_device = lambda: "cpu"  # type: ignore[assignment]
    try:
        return importlib.import_module(module_name)
    finally:
        torch.cuda.current_device = original_current_device  # type: ignore[assignment]


def _import_wan_symbol(module_name: str, symbol_name: str):
    module = _import_wan_module(module_name)
    return getattr(module, symbol_name)


def _patch_wan_flash_attention_fallback() -> bool:
    attention_module = _import_wan_module("wan.modules.attention")
    model_module = _import_wan_module("wan.modules.model")
    has_flash = bool(
        getattr(attention_module, "FLASH_ATTN_2_AVAILABLE", False)
        or getattr(attention_module, "FLASH_ATTN_3_AVAILABLE", False)
    )
    if has_flash:
        return False
    model_module.flash_attention = attention_module.attention
    return True


def load_wan_transformer(
    checkpoint_path: Path,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> nn.Module:
    """Load the frozen Wan2.1 T2V backbone from the official checkpoint dir."""
    _patch_wan_flash_attention_fallback()
    WanModel = _import_wan_symbol("wan.modules.model", "WanModel")

    checkpoint_path = Path(checkpoint_path)
    wan = WanModel.from_pretrained(checkpoint_path)
    wan.to(device=device, dtype=dtype)
    wan.eval()
    for param in wan.parameters():
        param.requires_grad = False
    return wan


def wan_block_count(wan: nn.Module) -> int:
    return len(wan.blocks)


def wan_inner_dim(wan: nn.Module) -> int:
    return int(wan.dim)


def wan_patch_size(wan: nn.Module) -> tuple[int, int, int]:
    return tuple(int(v) for v in wan.patch_size)


class MockWanBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.ff = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, **_: object) -> torch.Tensor:
        residual = x
        attn_input = self.norm(x)
        attn_out, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        x = residual + attn_out
        return x + self.ff(x)


class MockHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, out_dim * math.prod(patch_size))

    def forward(self, x: torch.Tensor, e: torch.Tensor | None = None) -> torch.Tensor:
        del e
        return self.proj(self.norm(x))


class MockWanTransformer(nn.Module):
    """Tiny Wan-like model for fast unit tests."""

    def __init__(
        self,
        num_blocks: int = 4,
        dim: int = 128,
        num_heads: int = 4,
        head_dim: int = 32,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        latent_channels: int = 16,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=dim,
            patch_size=patch_size,
            num_attention_heads=num_heads,
            attention_head_dim=head_dim,
        )
        self.dim = dim
        self.patch_size = patch_size
        self.out_dim = latent_channels
        self.freq_dim = dim
        self.patch_embedding = nn.Conv3d(
            latent_channels,
            dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.text_embedding = nn.Linear(4096, dim)
        self.time_embedding = nn.Sequential(
            nn.Linear(dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([MockWanBlock(dim, num_heads) for _ in range(num_blocks)])
        self.head = MockHead(dim, latent_channels, patch_size)
        self.freqs = torch.ones(1024, max(head_dim // 2, 1))

    def unpatchify(
        self,
        hidden_states: torch.Tensor,
        grid_sizes: Iterable[tuple[int, int, int]] | torch.Tensor,
    ) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        for sample, grid in zip(hidden_states, grid_sizes):
            f, h, w = [int(v) for v in grid]
            sample = sample[: f * h * w].view(f, h, w, *self.patch_size, self.out_dim)
            sample = torch.einsum("fhwpqrc->cfphqwr", sample)
            sample = sample.reshape(
                self.out_dim,
                f * self.patch_size[0],
                h * self.patch_size[1],
                w * self.patch_size[2],
            )
            outputs.append(sample)
        return outputs

    def forward(
        self,
        x: list[torch.Tensor],
        t: torch.Tensor,
        context: list[torch.Tensor],
        seq_len: int,
        **_: object,
    ) -> list[torch.Tensor]:
        del t, context
        patched = [self.patch_embedding(sample.unsqueeze(0)) for sample in x]
        grid_sizes = [tuple(tensor.shape[2:]) for tensor in patched]
        seqs = [tensor.flatten(2).transpose(1, 2) for tensor in patched]
        hidden = torch.cat(
            [
                torch.cat(
                    [seq, seq.new_zeros(1, seq_len - seq.shape[1], seq.shape[2])],
                    dim=1,
                )
                for seq in seqs
            ],
            dim=0,
        )
        for block in self.blocks:
            hidden = block(hidden)
        hidden = self.head(hidden)
        return self.unpatchify(hidden, grid_sizes)
