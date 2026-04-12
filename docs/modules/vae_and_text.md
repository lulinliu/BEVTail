# Module Spec: Wan-VAE and umT5 Bridges

**Files**:
- `bev_wan/models/wan_vae.py`
- `bev_wan/models/umt5_bridge.py`

## 1. Wan-VAE Bridge

### Purpose

Wrap the pretrained Wan-VAE for encoding videos into latents and decoding latents back to videos. Frozen at all times.

### Contract

```python
class WanVAEBridge(nn.Module):
    def __init__(self, vae_path: Path, dtype: torch.dtype = torch.bfloat16): ...

    def encode(self, video: Tensor) -> Tensor:
        """
        Args:
            video: (N, 3, T, H, W) in [0, 1]
        Returns:
            latent: (N, 16, T', H/8, W/8) scaled
            T' = (T - 1) // 4 + 1   (causal temporal compression)
        """

    def decode(self, latent: Tensor) -> Tensor:
        """
        Args:
            latent: (N, 16, T', H/8, W/8) scaled
        Returns:
            video: (N, 3, T, H, W) in [0, 1]
        """
```

### Implementation

```python
import torch
import torch.nn as nn
from diffusers import AutoencoderKLWan   # or Wan-specific VAE class


class WanVAEBridge(nn.Module):
    def __init__(self, vae_path, dtype=torch.bfloat16):
        super().__init__()
        self.vae = AutoencoderKLWan.from_pretrained(vae_path, torch_dtype=dtype)
        # Freeze
        for p in self.vae.parameters():
            p.requires_grad = False
        self.vae.eval()

        self.scale_factor = self.vae.config.scaling_factor  # read from config

    @torch.no_grad()
    def encode(self, video: torch.Tensor) -> torch.Tensor:
        """
        video: (N, 3, T, H, W) in [0, 1]
        """
        # Convert to [-1, 1]
        x = video * 2.0 - 1.0

        # Wan-VAE expects (N, 3, T, H, W) → returns (N, 16, T', H/8, W/8)
        latent_dist = self.vae.encode(x.to(self.vae.dtype)).latent_dist
        latent = latent_dist.sample()   # or .mode() for determinism
        latent = latent * self.scale_factor
        return latent

    @torch.no_grad()
    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        x = latent / self.scale_factor
        video = self.vae.decode(x.to(self.vae.dtype)).sample
        # video: (N, 3, T, H, W) in [-1, 1]
        video = (video + 1.0) / 2.0
        return video.clamp(0, 1)
```

### Chunked Decode (Memory Safety)

For long videos, decode may OOM. Provide a chunked version:

```python
def decode_chunked(self, latent, chunk_size=2):
    """Decode temporal chunks to save memory."""
    chunks = []
    for t_start in range(0, latent.shape[2], chunk_size):
        t_end = min(t_start + chunk_size, latent.shape[2])
        chunk = self.decode(latent[:, :, t_start:t_end])
        chunks.append(chunk)
    return torch.cat(chunks, dim=2)
```

### Frame-Wise Encode Bridge (Important)

Wan-VAE's causal temporal compression means `T=8 → T'=3` (lossy in time). For **frame-wise BEV alignment**, we may want to encode each frame independently:

```python
def encode_framewise(self, video):
    """
    Encode each frame independently (no temporal mixing).
    Loses Wan-VAE's temporal modeling but preserves per-frame BEV correspondence.

    Args:
        video: (N, 3, T, H, W)
    Returns:
        latent: (N, 16, T, H/8, W/8) — note T, not T'
    """
    N, C, T, H, W = video.shape
    # Treat each frame as T=1
    frames_flat = video.permute(0, 2, 1, 3, 4).reshape(N * T, C, 1, H, W)
    latents_flat = self.encode(frames_flat)   # (N*T, 16, 1, H/8, W/8)
    latents = latents_flat.reshape(N, T, 16, H // 8, W // 8).permute(0, 2, 1, 3, 4)
    return latents
```

**Choice**: use `encode_framewise` for the BEV LSS encoder input (preserves T alignment), use standard `encode` for target latents (preserves Wan-VAE temporal modeling).

### Tests

```python
def test_wan_vae_roundtrip(device):
    vae = WanVAEBridge(VAE_PATH).to(device)
    video = torch.rand(1, 3, 8, 384, 672, device=device)
    latent = vae.encode(video)
    assert latent.shape == (1, 16, 3, 48, 84)   # T' = 3
    reconstructed = vae.decode(latent)
    assert reconstructed.shape == video.shape
    mse = (video - reconstructed).pow(2).mean()
    assert mse < 0.1

def test_wan_vae_framewise():
    vae = WanVAEBridge(VAE_PATH)
    video = torch.rand(1, 3, 8, 384, 672)
    latent_fw = vae.encode_framewise(video)
    assert latent_fw.shape == (1, 16, 8, 48, 84)   # T preserved
```

## 2. umT5 Text Encoder Bridge

### Purpose

Wrap the pretrained umT5-XXL text encoder used by Wan2.1. Since it's large (~11B params), we **precompute** embeddings offline and cache them.

### Contract

```python
class UMT5TextEncoder(nn.Module):
    def __init__(self, path: Path, device: torch.device | str = "cpu"): ...

    def encode(self, prompts: list[str], max_length: int = 256) -> tuple[Tensor, Tensor]:
        """
        Args:
            prompts: list of B strings
        Returns:
            text_emb: (B, max_length, 4096) bf16
            attention_mask: (B, max_length) bool
        """

    def null_embedding(self, max_length: int = 256) -> Tensor:
        """
        Empty prompt embedding for CFG.
        Returns:
            emb: (1, max_length, 4096)
        """
```

### Implementation

```python
import torch
from transformers import UMT5EncoderModel, UMT5Tokenizer


class UMT5TextEncoder(nn.Module):
    def __init__(self, path, device="cpu", dtype=torch.bfloat16):
        super().__init__()
        self.tokenizer = UMT5Tokenizer.from_pretrained(path)
        self.encoder = UMT5EncoderModel.from_pretrained(path, torch_dtype=dtype)
        self.encoder.eval()
        for p in self.encoder.parameters():
            p.requires_grad = False
        self.encoder.to(device)
        self.device = device

    @torch.no_grad()
    def encode(self, prompts, max_length=256):
        tokens = self.tokenizer(
            prompts,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        input_ids = tokens["input_ids"].to(self.device)
        attention_mask = tokens["attention_mask"].to(self.device)
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        emb = outputs.last_hidden_state   # (B, L, 4096)
        return emb, attention_mask.bool()

    @torch.no_grad()
    def null_embedding(self, max_length=256):
        emb, mask = self.encode([""], max_length=max_length)
        return emb[0], mask[0]
```

### Precomputation Script

```python
# scripts/precompute_text_emb.py

import argparse
import json
from pathlib import Path

import torch

from bev_wan.models.umt5_bridge import UMT5TextEncoder


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--umt5-path", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--prompts-json", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    # Default prompts
    prompts = {
        "default": "driving scene from a 6-camera rig, daytime, urban environment",
        "rainy": "driving scene from a 6-camera rig, rainy weather, wet roads",
        "night": "driving scene from a 6-camera rig, nighttime, street lights",
        "highway": "driving scene from a 6-camera rig, highway driving, high speed",
        "null": "",
    }
    if args.prompts_json:
        prompts.update(json.loads(args.prompts_json.read_text()))

    encoder = UMT5TextEncoder(args.umt5_path, device=args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name, prompt in prompts.items():
        emb, mask = encoder.encode([prompt])
        torch.save({
            "emb": emb[0].cpu().to(torch.bfloat16),
            "attention_mask": mask[0].cpu(),
            "prompt": prompt,
        }, args.out_dir / f"{name}.pt")
        print(f"saved {name}: {emb.shape}")


if __name__ == "__main__":
    main()
```

### Dataset Integration

The dataset picks a text embedding per sample:

```python
class SixCamBEVDataset(Dataset):
    def __init__(self, config):
        ...
        self.text_emb_cache = self._load_text_emb_cache(config.text_emb_cache_root)

    def _load_text_emb_cache(self, root):
        cache = {}
        for path in root.glob("*.pt"):
            cache[path.stem] = torch.load(path)
        return cache

    def __getitem__(self, idx):
        ...
        # For v1, always use "default"
        text_data = self.text_emb_cache["default"]
        sample["text_emb"] = text_data["emb"]
        sample["text_attention_mask"] = text_data["attention_mask"]
        return sample
```

Later, we can sample prompts based on scene attributes (weather tags, time of day) if those are available.

### Tests

```python
def test_umt5_encode_shape():
    enc = UMT5TextEncoder(UMT5_PATH, device="cpu")
    emb, mask = enc.encode(["test prompt", "another prompt"])
    assert emb.shape == (2, 256, 4096)
    assert mask.shape == (2, 256)
    assert mask.dtype == torch.bool

def test_umt5_null_emb():
    enc = UMT5TextEncoder(UMT5_PATH, device="cpu")
    null, _ = enc.null_embedding()
    assert null.shape == (256, 4096)
```

## Pitfalls

1. **Wan-VAE temporal compression**: not trivially `T // 4`. It's `(T-1) // 4 + 1` due to causal behavior. Verify on load by encoding a known shape.
2. **Scaling factor**: must be applied on encode and inverted on decode. Forgetting this leads to extremely bad reconstructions.
3. **umT5 vs T5**: these are different tokenizers and encoders. Don't mix tokenizers.
4. **Text cache staleness**: if you change prompts or tokenizer, re-run the precompute script.
5. **Device placement**: umT5 is large. Use CPU for precomputation to save GPU memory. Don't load it on GPU in the training loop.
