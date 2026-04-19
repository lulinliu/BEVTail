from __future__ import annotations

import torch
import torch.nn as nn

from bev_wan.models.wan_lora import inject_lora_into_wan


class _TinySelfAttention(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.q(x)
        k = self.k(x)
        v = self.v(x)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / (x.shape[-1] ** 0.5), dim=-1)
        return self.o(torch.matmul(attn, v))


class _TinyWanBlock(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.self_attn = _TinySelfAttention(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(), nn.Linear(dim * 2, dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(x)
        return x + self.ffn(x)


class TinyWan(nn.Module):
    def __init__(self, dim: int = 16, num_blocks: int = 2) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([_TinyWanBlock(dim) for _ in range(num_blocks)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x)
        return x


def test_lora_injection_is_noop_until_b_changes() -> None:
    torch.manual_seed(0)
    model = TinyWan()
    x = torch.randn(2, 5, 16)
    y_before = model(x).detach()

    lora_params = inject_lora_into_wan(model, rank=4, alpha=2)
    assert len(lora_params) == 16

    y_after = model(x).detach()
    assert torch.allclose(y_before, y_after, atol=1e-5)

    with torch.no_grad():
        first_b = next(parameter for name, parameter in model.named_parameters() if "lora_B" in name)
        first_b.normal_(std=1e-3)
    y_changed = model(x).detach()
    assert not torch.allclose(y_before, y_changed)


def test_lora_backward_only_updates_lora_params() -> None:
    torch.manual_seed(0)
    model = TinyWan()
    lora_params = inject_lora_into_wan(model, rank=4, alpha=2)

    x = torch.randn(2, 5, 16)
    loss = model(x).sum()
    loss.backward()

    assert all(parameter.grad is not None for parameter in lora_params)
    for name, parameter in model.named_parameters():
        if "lora_A" in name or "lora_B" in name:
            continue
        assert parameter.grad is None, f"{name} unexpectedly received grad"
