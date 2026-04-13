from __future__ import annotations

from types import SimpleNamespace

import torch
import torch.nn as nn


class MockWanVAE(nn.Module):
    def __init__(self, latent_channels: int = 16) -> None:
        super().__init__()
        self.latent_channels = latent_channels

    def _temporal_size(self, frames: int) -> int:
        return max(1, frames // 4 + 1)

    def encode(self, video: torch.Tensor) -> torch.Tensor:
        n, _, t, h, w = video.shape
        t_prime = self._temporal_size(t)
        x = torch.nn.functional.interpolate(
            video.float(),
            size=(t_prime, max(h // 8, 1), max(w // 8, 1)),
            mode="trilinear",
            align_corners=False,
        )
        x = x.mean(dim=1, keepdim=True).repeat(1, self.latent_channels, 1, 1, 1)
        return x

    def decode(self, latent: torch.Tensor) -> torch.Tensor:
        n, _, t_prime, h, w = latent.shape
        t = max(1, (t_prime - 1) * 4)
        x = torch.nn.functional.interpolate(
            latent[:, :3].float(),
            size=(t, h * 8, w * 8),
            mode="trilinear",
            align_corners=False,
        )
        return x.clamp(0.0, 1.0)


def build_test_components(device: torch.device) -> SimpleNamespace:
    from bev_wan.models.bev_depth_head import BEVDepthHead
    from bev_wan.models.bev_encoder import BEVEncoder
    from bev_wan.models.bev_token_projector import BEVTokenProjector
    from bev_wan.models.frustum_sampler import FrustumSampler
    from bev_wan.models.wan_backbone import MockWanTransformer
    from bev_wan.models.wan_bev_decoder import WanBEVDecoder
    from bev_wan.training.freeze import apply_freeze

    torch.manual_seed(1234)
    wan_transformer = MockWanTransformer(
        num_blocks=4,
        dim=128,
        num_heads=4,
        head_dim=32,
        patch_size=(1, 1, 1),
    ).to(device)
    wan_vae = MockWanVAE().to(device)
    bev_encoder = BEVEncoder(in_channels=16, lss_channels=32, backbone_channels=128).to(device)
    bev_depth_head = BEVDepthHead(in_channels=128, mode="height").to(device)
    frustum_sampler = FrustumSampler(bev_channels=128).to(device)
    bev_projector = BEVTokenProjector(in_dim=128, out_dim=128).to(device)
    wan_bev_decoder = WanBEVDecoder(
        wan_transformer,
        num_perceiver_blocks=2,
        num_exchange_blocks=1,
        perceiver_insert_every=2,
        exchange_insert_at=(3,),
    ).to(device)

    components = SimpleNamespace(
        device=device,
        wan_transformer=wan_transformer,
        wan_vae=wan_vae,
        bev_encoder=bev_encoder,
        bev_depth_head=bev_depth_head,
        frustum_sampler=frustum_sampler,
        bev_projector=bev_projector,
        wan_bev_decoder=wan_bev_decoder,
    )
    apply_freeze(components)
    return components


def test_training_step_decreases_loss(synthetic_batch, device):
    from bev_wan.training.forward import training_step
    from bev_wan.training.optim import build_optimizer
    from bev_wan.training.schedulers import FlowMatchScheduler

    components = build_test_components(device)
    optimizer, _ = build_optimizer(components, learning_rate=1e-2, warmup_steps=1)
    scheduler = FlowMatchScheduler(shift=5.0)
    loss_weights = {"rgb": 1.0, "depth": 0.1, "graph": 0.0}

    losses = []
    for _ in range(3):
        torch.manual_seed(0)
        optimizer.zero_grad(set_to_none=True)
        loss_dict = training_step(synthetic_batch, components, scheduler, loss_weights)
        loss_dict["loss"].backward()
        optimizer.step()
        losses.append(loss_dict["loss"].item())

    assert all(torch.isfinite(torch.tensor(losses)))
    assert any(loss < losses[0] for loss in losses[1:]), f"Loss did not decrease: {losses}"
