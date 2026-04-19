from __future__ import annotations

from pathlib import Path

import torch


def load_text_embedding(cache_root: Path, name: str = "default") -> tuple[torch.Tensor, torch.Tensor]:
    cache_path = cache_root / f"{name}.pt"
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    emb = payload["emb"].to(dtype=torch.bfloat16, device="cpu")
    mask_key = "mask" if "mask" in payload else "attention_mask"
    mask = payload[mask_key].to(dtype=torch.bool, device="cpu")
    return emb, mask


def load_text_embedding_for_uuid(
    cache_root: Path,
    uuid: str,
    fallback_name: str = "default",
) -> tuple[torch.Tensor, torch.Tensor]:
    per_uuid_path = cache_root / "per_uuid" / f"{uuid}.pt"
    if per_uuid_path.exists():
        payload = torch.load(per_uuid_path, map_location="cpu", weights_only=True)
        emb = payload["emb"].to(dtype=torch.bfloat16, device="cpu")
        mask_key = "mask" if "mask" in payload else "attention_mask"
        mask = payload[mask_key].to(dtype=torch.bool, device="cpu")
        return emb, mask
    return load_text_embedding(cache_root, fallback_name)
