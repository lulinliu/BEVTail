from __future__ import annotations

import torch

from bev_wan.models.cross_view_attention import CrossViewAttention


def test_cross_view_attention_is_zero_with_zero_init_out_proj() -> None:
    module = CrossViewAttention(dim=32, num_heads=4)
    hidden = torch.randn(6, 10, 32)
    plucker = torch.randn(6, 10, 6)

    out_zero = module(torch.zeros_like(hidden), torch.zeros_like(plucker), num_views=3, spatial_per_time=5, temporal=2)
    out_nonzero = module(hidden, plucker, num_views=3, spatial_per_time=5, temporal=2)

    assert torch.allclose(out_zero, torch.zeros_like(out_zero))
    assert torch.allclose(out_nonzero, torch.zeros_like(out_nonzero))


def test_cross_view_attention_gradients_flow_after_out_proj_perturbation() -> None:
    module = CrossViewAttention(dim=32, num_heads=4)
    with torch.no_grad():
        module.to_out.weight.normal_(std=1e-3)

    hidden = torch.randn(6, 10, 32, requires_grad=True)
    plucker = torch.randn(6, 10, 6)
    out = module(hidden, plucker, num_views=3, spatial_per_time=5, temporal=2)
    out.sum().backward()

    assert module.to_q.weight.grad is not None
    assert module.to_k.weight.grad is not None
    assert module.to_v.weight.grad is not None
    assert module.alpha.grad is not None
