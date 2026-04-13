from __future__ import annotations

from pathlib import Path

import pytest
import torch


@pytest.mark.requires_gpu
@pytest.mark.requires_wan_checkpoints
def test_wan_backbone_loads_real(checkpoint_dir: Path, device, has_cuda: bool):
    if not has_cuda:
        pytest.skip("requires cuda")

    from bev_wan.models.wan_backbone import (
        load_wan_transformer,
        wan_block_count,
        wan_inner_dim,
        wan_patch_size,
    )

    wan = load_wan_transformer(checkpoint_dir, device=device)

    total = sum(p.numel() for p in wan.parameters())
    assert 13_000_000_000 < total < 16_000_000_000
    assert wan_block_count(wan) == 40
    assert wan_inner_dim(wan) == 5120
    assert wan_patch_size(wan) == (1, 2, 2)
    assert not wan.training

    for name, param in wan.named_parameters():
        assert not param.requires_grad, f"Expected frozen param, got trainable: {name}"


def test_mock_wan_backbone_forward_shape(device):
    from bev_wan.models.wan_backbone import MockWanTransformer

    wan = MockWanTransformer(
        num_blocks=4,
        dim=128,
        num_heads=4,
        head_dim=32,
        patch_size=(1, 2, 2),
        latent_channels=16,
    ).to(device)

    hidden = torch.randn(1, 16, 3, 12, 20, device=device)
    timesteps = torch.rand(1, device=device)
    context = [torch.randn(8, 4096, device=device)]

    output = wan([hidden[0]], timesteps, context, seq_len=360)

    assert isinstance(output, list)
    assert len(output) == 1
    assert output[0].shape == hidden[0].shape


def test_load_wan_transformer_freezes_fake_backend(monkeypatch, tmp_path, device):
    from bev_wan.models import wan_backbone

    class FakeWan(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dim = 5120
            self.patch_size = (1, 2, 2)
            self.blocks = torch.nn.ModuleList([torch.nn.Linear(2, 2) for _ in range(4)])

        @classmethod
        def from_pretrained(cls, checkpoint_path):
            assert checkpoint_path == tmp_path
            return cls()

    monkeypatch.setattr(wan_backbone, "_import_wan_symbol", lambda *_: FakeWan)

    wan = wan_backbone.load_wan_transformer(tmp_path, device=device)

    assert not wan.training
    assert wan_backbone.wan_block_count(wan) == 4
    assert wan_backbone.wan_inner_dim(wan) == 5120
    assert wan_backbone.wan_patch_size(wan) == (1, 2, 2)
    assert all(not p.requires_grad for p in wan.parameters())


def test_load_wan_transformer_patches_flash_attention_fallback(monkeypatch):
    from types import SimpleNamespace

    from bev_wan.models import wan_backbone

    fallback_attention = object()
    attention_module = SimpleNamespace(
        FLASH_ATTN_2_AVAILABLE=False,
        FLASH_ATTN_3_AVAILABLE=False,
        attention=fallback_attention,
    )
    model_module = SimpleNamespace(flash_attention=None)

    def _fake_import(module_name: str):
        if module_name == "wan.modules.attention":
            return attention_module
        if module_name == "wan.modules.model":
            return model_module
        raise AssertionError(f"unexpected module import: {module_name}")

    monkeypatch.setattr(wan_backbone, "_import_wan_module", _fake_import)

    patched = wan_backbone._patch_wan_flash_attention_fallback()

    assert patched is True
    assert model_module.flash_attention is fallback_attention
