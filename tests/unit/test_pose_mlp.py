from __future__ import annotations

import torch


def test_pose_mlp_shape(device):
    from bev_wan.models.pose_mlp import PoseMLP

    module = PoseMLP(in_dim=25, hidden_dim=64, out_dim=128).to(device)
    pose = torch.randn(5, 25, device=device)

    out = module(pose)

    assert out.shape == (5, 128)


def test_pose_mlp_distinguishes_views_after_warmup(device):
    from bev_wan.models.pose_mlp import PoseMLP

    module = PoseMLP(in_dim=25, hidden_dim=64, out_dim=128).to(device)
    optimizer = torch.optim.SGD(module.parameters(), lr=1.0)

    warmup_pose = torch.randn(5, 25, device=device)
    module(warmup_pose).mean().backward()
    optimizer.step()
    optimizer.zero_grad()

    pose_a = torch.randn(1, 25, device=device)
    pose_b = pose_a.clone()
    pose_b[:, 0] += 1.0

    assert not torch.allclose(module(pose_a), module(pose_b))


def test_pose_mlp_small_init_output(device):
    from bev_wan.models.pose_mlp import PoseMLP

    module = PoseMLP(in_dim=25, hidden_dim=64, out_dim=128).to(device)
    pose = torch.randn(5, 25, device=device)

    out = module(pose)

    assert out.abs().max() < 0.1
