from __future__ import annotations

import torch


def test_depth_head_shape_and_gradient(device):
    from bev_wan.models.bev_depth_head import BEVDepthHead

    head = BEVDepthHead(in_channels=32, mode="occupancy").to(device)
    bev = torch.randn(2, 2, 32, 20, 20, device=device, requires_grad=True)

    out = head(bev)

    assert out.shape == (2, 2, 1, 20, 20)
    assert torch.all(out >= 0.0)
    assert torch.all(out <= 1.0)

    out.mean().backward()
    assert bev.grad is not None
    assert any(param.grad is not None for param in head.parameters())
