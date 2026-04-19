from __future__ import annotations

import torch

from bev_wan.models.cam_id_embed import CamIDEmbed, PluckerMLP


def test_plucker_mlp_is_zero_at_init() -> None:
    mlp = PluckerMLP(in_dim=6, out_dim=32, hidden=8)
    x = torch.randn(2, 4, 6)
    out = mlp(x)
    assert out.shape == (2, 4, 32)
    assert torch.allclose(out, torch.zeros_like(out))


def test_cam_id_embed_returns_distinct_view_embeddings() -> None:
    embed = CamIDEmbed(num_views=6, dim=16)
    view_ids = torch.tensor([0, 1], dtype=torch.long)
    out = embed(view_ids)
    assert out.shape == (2, 16)
    assert not torch.allclose(out[0], out[1])
