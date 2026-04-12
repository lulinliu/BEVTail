from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F


@pytest.mark.requires_wan_checkpoints
@pytest.mark.requires_gpu
def test_wan_vae_roundtrip(vae_checkpoint_path: Path, device, has_cuda: bool):
    if not has_cuda:
        pytest.skip("requires cuda")

    from bev_wan.models.wan_vae import WanVAEBridge

    vae = WanVAEBridge(vae_checkpoint_path, device=device)

    video = torch.rand(1, 3, 8, 384, 672, device=device)
    latent = vae.encode(video)
    assert latent.shape == (1, 16, 3, 48, 84)

    reconstructed = vae.decode(latent)
    assert reconstructed.shape == video.shape
    mse = F.mse_loss(reconstructed, video)
    assert mse < 0.1


@pytest.mark.requires_wan_checkpoints
@pytest.mark.requires_gpu
def test_wan_vae_encode_framewise_preserves_time(vae_checkpoint_path: Path, device, has_cuda: bool):
    if not has_cuda:
        pytest.skip("requires cuda")

    from bev_wan.models.wan_vae import WanVAEBridge

    vae = WanVAEBridge(vae_checkpoint_path, device=device)
    video = torch.rand(1, 3, 8, 384, 672, device=device)

    latent = vae.encode_framewise(video)

    assert latent.shape == (1, 16, 8, 48, 84)


def test_wan_vae_bridge_shapes_and_scaling_with_fake_backend(monkeypatch):
    from bev_wan.models import wan_vae

    class FakeVAEModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))

    class FakeWanVAE:
        def __init__(self, vae_pth, dtype, device):
            self.model = FakeVAEModel()
            self.dtype = dtype
            self.device = device
            self.last_encode_input = None
            self.last_decode_input = None

        def encode(self, videos):
            self.last_encode_input = [video.clone() for video in videos]
            outputs = []
            for video in videos:
                mean = video.mean(dim=0, keepdim=True).repeat(16, 1, 1, 1)
                outputs.append(mean[:, ::4, ::8, ::8])
            return outputs

        def decode(self, zs):
            self.last_decode_input = [z.clone() for z in zs]
            outputs = []
            for z in zs:
                expanded = z[:3].repeat_interleave(4, dim=1).repeat_interleave(8, dim=2).repeat_interleave(8, dim=3)
                outputs.append(expanded[:, :8, :384, :672].clamp(-1, 1))
            return outputs

    monkeypatch.setattr(wan_vae, "_import_wan_symbol", lambda *_: FakeWanVAE)

    bridge = wan_vae.WanVAEBridge(Path("/tmp/fake_vae.pth"), device="cpu")
    video = torch.rand(2, 3, 8, 384, 672)
    latent = bridge.encode(video)
    decoded = bridge.decode(latent)
    framewise = bridge.encode_framewise(video)

    assert latent.shape == (2, 16, 2, 48, 84)
    assert decoded.shape == video.shape
    assert framewise.shape == (2, 16, 8, 48, 84)
    assert torch.all(bridge.backend.last_encode_input[0] >= -1.0)
    assert torch.all(bridge.backend.last_encode_input[0] <= 1.0)
    assert torch.all(decoded >= 0.0)
    assert torch.all(decoded <= 1.0)
    assert all(not p.requires_grad for p in bridge.model.parameters())
