from __future__ import annotations

from pathlib import Path

import pytest
import torch


@pytest.mark.requires_wan_checkpoints
@pytest.mark.requires_gpu
def test_umt5_encode(umt5_checkpoint_path: Path, umt5_tokenizer_path: Path, has_cuda: bool):
    if not has_cuda:
        pytest.skip("requires cuda")

    from bev_wan.models.umt5_bridge import UMT5TextEncoder

    encoder = UMT5TextEncoder(
        checkpoint_path=umt5_checkpoint_path,
        tokenizer_path=umt5_tokenizer_path,
        device="cpu",
    )

    emb, mask = encoder.encode(
        ["daytime urban driving", "rainy highway driving"],
        max_length=256,
    )

    assert emb.shape == (2, 256, 4096)
    assert emb.dtype == torch.bfloat16
    assert mask.shape == (2, 256)
    assert mask.dtype == torch.bool


@pytest.mark.requires_wan_checkpoints
@pytest.mark.requires_gpu
def test_umt5_null_embedding(umt5_checkpoint_path: Path, umt5_tokenizer_path: Path, has_cuda: bool):
    if not has_cuda:
        pytest.skip("requires cuda")

    from bev_wan.models.umt5_bridge import UMT5TextEncoder

    encoder = UMT5TextEncoder(
        checkpoint_path=umt5_checkpoint_path,
        tokenizer_path=umt5_tokenizer_path,
        device="cpu",
    )

    emb, mask = encoder.null_embedding(max_length=256)

    assert emb.shape == (256, 4096)
    assert emb.dtype == torch.bfloat16
    assert mask.shape == (256,)
    assert mask.dtype == torch.bool


def test_umt5_encode_with_fake_backend(monkeypatch):
    from bev_wan.models import umt5_bridge

    class FakeEncoderModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    class FakeT5EncoderModel:
        def __init__(self, text_len, dtype, device, checkpoint_path, tokenizer_path):
            assert text_len == 512
            self.model = FakeEncoderModel()
            self.dtype = dtype
            self.device = device
            self.checkpoint_path = checkpoint_path
            self.tokenizer_path = tokenizer_path

        def __call__(self, prompts, device):
            del device
            outputs = []
            for index, prompt in enumerate(prompts):
                length = 0 if prompt == "" else min(4 + index, 6)
                tensor = torch.full((length, 4096), float(index + 1), dtype=torch.float32)
                outputs.append(tensor)
            return outputs

    monkeypatch.setattr(umt5_bridge, "_import_wan_symbol", lambda *_: FakeT5EncoderModel)

    encoder = umt5_bridge.UMT5TextEncoder(
        checkpoint_path=Path("/tmp/fake_umt5.pth"),
        tokenizer_path=Path("/tmp/tokenizer"),
        device="cpu",
    )

    emb, mask = encoder.encode(["front view", "rear view"], max_length=8)
    null_emb, null_mask = encoder.null_embedding(max_length=8)

    assert emb.shape == (2, 8, 4096)
    assert emb.dtype == torch.bfloat16
    assert mask.dtype == torch.bool
    assert mask[0].sum().item() == 4
    assert mask[1].sum().item() == 5
    assert null_emb.shape == (8, 4096)
    assert null_mask.shape == (8,)
    assert null_mask.sum().item() == 0
    assert all(not p.requires_grad for p in encoder.encoder.parameters())
