from __future__ import annotations

import torch


def test_exchange_preserves_shape(device):
    from bev_wan.models.cross_view_exchange import CrossViewExchange

    module = CrossViewExchange(dim=128, num_summary_tokens=16, num_heads=4).to(device)
    hidden = torch.randn(5, 64, 128, device=device)

    out = module(hidden, num_views=5)

    assert out.shape == hidden.shape


def test_exchange_mixes_views_after_warmup(device):
    from bev_wan.models.cross_view_exchange import CrossViewExchange

    module = CrossViewExchange(dim=128, num_summary_tokens=16, num_heads=4).to(device)
    with torch.no_grad():
        module.to_out.weight.fill_(1e-2)

    hidden_a = torch.randn(5, 64, 128, device=device)
    hidden_b = hidden_a.clone()
    hidden_b[3, :, 0] += 0.5

    out_a = module(hidden_a, num_views=5)
    out_b = module(hidden_b, num_views=5)

    assert not torch.allclose(out_a[0], out_b[0])


def test_exchange_identical_views_stay_identical(device):
    from bev_wan.models.cross_view_exchange import CrossViewExchange

    module = CrossViewExchange(dim=128, num_summary_tokens=16, num_heads=4).to(device)
    single = torch.randn(1, 64, 128, device=device)
    hidden = single.expand(5, -1, -1).contiguous()

    out = module(hidden, num_views=5)

    for view_idx in range(1, 5):
        assert torch.allclose(out[0], out[view_idx], atol=1e-5)
