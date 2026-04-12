from __future__ import annotations

import torch


def test_perceiver_ca_shape(device):
    from bev_wan.models.perceiver_ca import PerceiverCrossAttention

    module = PerceiverCrossAttention(dim=128, num_heads=4, head_dim=32, cross_kv_dim=128).to(device)
    hidden = torch.randn(5, 100, 128, device=device)
    bev = torch.randn(5, 3, 50, 128, device=device)

    out = module(hidden, bev)

    assert out.shape == hidden.shape


def test_perceiver_ca_has_q_and_kv_gradients_after_warmup(device):
    from bev_wan.models.perceiver_ca import PerceiverCrossAttention

    module = PerceiverCrossAttention(dim=128, num_heads=4, head_dim=32, cross_kv_dim=128).to(device)
    optimizer = torch.optim.SGD(module.parameters(), lr=1.0)

    hidden = torch.randn(5, 100, 128, device=device)
    bev = torch.randn(5, 3, 50, 128, device=device)
    warmup_loss = module(hidden, bev).pow(2).mean()
    warmup_loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    hidden = torch.randn(5, 100, 128, device=device, requires_grad=True)
    bev = torch.randn(5, 3, 50, 128, device=device, requires_grad=True)
    out = module(hidden, bev)
    out.sum().backward()

    assert hidden.grad is not None
    assert bev.grad is not None
    assert module.to_q.weight.grad is not None
    assert module.to_k.weight.grad is not None
    assert module.to_v.weight.grad is not None
