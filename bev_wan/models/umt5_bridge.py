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


class UMT5TextEncoder(nn.Module):
    def __init__(
        self,
        checkpoint_path: Path,
        tokenizer_path: Path,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
        text_len: int = 512,
    ) -> None:
        super().__init__()
        T5EncoderModel = _import_wan_symbol("wan.modules.t5", "T5EncoderModel")

        self.device = torch.device(device)
        self.dtype = dtype
        self.text_len = text_len
        self.backend = T5EncoderModel(
            text_len=text_len,
            dtype=dtype,
            device=self.device,
            checkpoint_path=str(checkpoint_path),
            tokenizer_path=str(tokenizer_path),
        )
        self.encoder = self.backend.model
        self.encoder.eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

    @torch.no_grad()
    def encode(
        self,
        prompts: list[str],
        max_length: int = 256,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        context = self.backend(prompts, self.device)
        batch = len(context)
        emb = torch.zeros(
            batch,
            max_length,
            4096,
            device=self.device,
            dtype=self.dtype,
        )
        mask = torch.zeros(batch, max_length, device=self.device, dtype=torch.bool)
        for idx, sample in enumerate(context):
            sample = sample.to(device=self.device, dtype=self.dtype)
            valid = min(sample.shape[0], max_length)
            emb[idx, :valid] = sample[:valid]
            mask[idx, :valid] = True
        return emb, mask

    @torch.no_grad()
    def null_embedding(self, max_length: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
        emb, mask = self.encode([""], max_length=max_length)
        return emb[0], mask[0]
