from __future__ import annotations

import torch

from bev_wan.models.visibility_head import VisibilityHead


def test_visibility_head_shape() -> None:
    head = VisibilityHead(in_dim=32)
    hidden = torch.randn(4, 12, 32)
    logits = head(hidden)
    assert logits.shape == (4, 12, 1)
