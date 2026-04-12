from __future__ import annotations

import torch


def test_projector_shape(device):
    from bev_wan.models.bev_token_projector import BEVTokenProjector

    projector = BEVTokenProjector(in_dim=32, out_dim=64).to(device)
    tokens = torch.randn(1, 2, 12, 32, device=device)

    out = projector(tokens)

    assert out.shape == (1, 2, 12, 64)
