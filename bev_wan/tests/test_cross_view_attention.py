from __future__ import annotations

import torch

from bev_wan.models.cross_view_attention import CrossViewAttention, pairwise_ray_distance_between


def test_adjacent_cva_zero_init_returns_zero() -> None:
    module = CrossViewAttention(dim=32, num_heads=4)
    hidden = torch.randn(6, 10, 32)
    plucker = torch.randn(6, 10, 6)

    out_zero = module(torch.zeros_like(hidden), torch.zeros_like(plucker), num_views=6, spatial_per_time=5, temporal=2)
    out_nonzero = module(hidden, plucker, num_views=6, spatial_per_time=5, temporal=2)

    assert torch.allclose(out_zero, torch.zeros_like(out_zero))
    assert torch.allclose(out_nonzero, torch.zeros_like(out_nonzero))


def test_adjacent_cva_gradients_flow() -> None:
    module = CrossViewAttention(dim=32, num_heads=4)
    with torch.no_grad():
        module.to_out.weight.normal_(std=1e-3)

    hidden = torch.randn(6, 10, 32, requires_grad=True)
    plucker = torch.randn(6, 10, 6)
    out = module(hidden, plucker, num_views=6, spatial_per_time=5, temporal=2)
    out.sum().backward()

    assert module.to_q.weight.grad is not None
    assert module.to_k.weight.grad is not None
    assert module.to_v.weight.grad is not None
    assert module.to_out.weight.grad is not None
    assert module.alpha.grad is not None


def test_adjacent_cva_non_edges_do_not_affect_output() -> None:
    module = CrossViewAttention(dim=16, num_heads=4, view_edges=((0, 1),))
    with torch.no_grad():
        module.to_out.weight.normal_(std=1e-3)

    hidden = torch.randn(4, 6, 16)
    plucker = torch.randn(4, 6, 6)
    changed = hidden.clone()
    changed[3].normal_(mean=10.0, std=2.0)

    out = module(hidden, plucker, num_views=4, spatial_per_time=3, temporal=2)
    out_changed = module(changed, plucker, num_views=4, spatial_per_time=3, temporal=2)

    assert torch.allclose(out[:2], out_changed[:2], atol=1e-6, rtol=1e-6)


def test_adjacent_cva_matches_full_edge_loop_shape() -> None:
    module = CrossViewAttention(dim=16, num_heads=4)
    hidden = torch.randn(6, 8, 16)
    plucker = torch.randn(6, 8, 6)

    out = module(hidden, plucker, num_views=6, spatial_per_time=4, temporal=2)

    assert out.shape == hidden.shape


def test_pairwise_ray_distance_between_shape() -> None:
    query_plucker = torch.randn(3, 5, 6)
    key_plucker = torch.randn(3, 7, 6)

    distance = pairwise_ray_distance_between(query_plucker, key_plucker)

    assert distance.shape == (3, 5, 7)
