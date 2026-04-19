from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from bev_wan.models.wan_multiview_decoder import WanMultiViewDecoder


class _TinySelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        q = self.q(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch, seq, self.dim)
        return self.o(out)


class _TinyCrossAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        batch, seq, _ = x.shape
        context_len = context.shape[1]
        q = self.q(x).view(batch, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(context).view(batch, context_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(context).view(batch, context_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5), dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(batch, seq, self.dim)
        return self.o(out)


class _TinyWanBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        self.self_attn = _TinySelfAttention(dim, num_heads)
        self.cross_attn = _TinyCrossAttention(dim, num_heads)
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Linear(dim * 4, dim),
        )
        self.norm = nn.LayerNorm(dim)

    def forward(
        self,
        x: torch.Tensor,
        e: torch.Tensor,
        seq_lens: torch.Tensor,
        grid_sizes: torch.Tensor,
        freqs: torch.Tensor | None,
        context: torch.Tensor,
        context_lens: torch.Tensor | None,
    ) -> torch.Tensor:
        del e, seq_lens, grid_sizes, freqs, context_lens
        x = x + self.self_attn(self.norm(x))
        x = x + self.cross_attn(self.norm(x), context)
        return x + self.ffn(x)


class _TinyHead(nn.Module):
    def __init__(self, dim: int, out_dim: int, patch_size: tuple[int, int, int]) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.proj = nn.Linear(dim, out_dim * patch_size[0] * patch_size[1] * patch_size[2])

    def forward(self, x: torch.Tensor, e: torch.Tensor | None = None) -> torch.Tensor:
        del e
        return self.proj(self.norm(x))


class TinyWanTransformer(nn.Module):
    def __init__(
        self,
        num_blocks: int = 4,
        dim: int = 64,
        num_heads: int = 4,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        latent_channels: int = 16,
    ) -> None:
        super().__init__()
        self.config = SimpleNamespace(
            hidden_size=dim,
            num_attention_heads=num_heads,
            attention_head_dim=dim // num_heads,
        )
        self.dim = dim
        self.patch_size = patch_size
        self.out_dim = latent_channels
        self.freq_dim = dim
        self.patch_embedding = nn.Conv3d(
            latent_channels,
            dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.text_embedding = nn.Linear(4096, dim)
        self.time_embedding = nn.Sequential(nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        self.blocks = nn.ModuleList([_TinyWanBlock(dim, num_heads) for _ in range(num_blocks)])
        self.head = _TinyHead(dim, latent_channels, patch_size)
        self.register_buffer("freqs", torch.ones(1024, max(dim // num_heads // 2, 1)))

    def unpatchify(self, hidden_states: torch.Tensor, grid_sizes: torch.Tensor) -> list[torch.Tensor]:
        outputs: list[torch.Tensor] = []
        patch_t, patch_h, patch_w = self.patch_size
        for sample, grid in zip(hidden_states, grid_sizes):
            frames, height, width = [int(v) for v in grid]
            sample = sample[: frames * height * width].view(
                frames,
                height,
                width,
                patch_t,
                patch_h,
                patch_w,
                self.out_dim,
            )
            sample = torch.einsum("fhwtpqc->cfthpwq", sample)
            outputs.append(
                sample.reshape(
                    self.out_dim,
                    frames * patch_t,
                    height * patch_h,
                    width * patch_w,
                )
            )
        return outputs


def _run_vanilla_multiview(
    wan: TinyWanTransformer,
    z_input: torch.Tensor,
    per_view_timestep: torch.Tensor,
    text_emb: torch.Tensor,
    text_mask: torch.Tensor,
) -> torch.Tensor:
    del text_mask
    batch, views = z_input.shape[:2]
    z_flat = z_input.reshape(batch * views, *z_input.shape[2:])
    hidden = wan.patch_embedding(z_flat)
    grid_sizes = torch.tensor(hidden.shape[2:], device=z_input.device, dtype=torch.long).unsqueeze(0).expand(batch * views, -1)
    hidden = hidden.flatten(2).transpose(1, 2)

    timesteps = per_view_timestep.reshape(batch * views).float()
    half = wan.freq_dim // 2
    freq = torch.pow(10000, -torch.arange(half, device=z_input.device, dtype=timesteps.dtype) / max(half, 1))
    sinusoid = torch.outer(timesteps, freq)
    time_input = torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)
    e = wan.time_embedding(time_input)
    e0 = wan.time_projection(e).unflatten(1, (6, e.shape[-1]))

    context = wan.text_embedding(text_emb)
    context = context[:, None].expand(-1, views, -1, -1).reshape(batch * views, text_emb.shape[1], wan.dim)
    seq_lens = torch.full((batch * views,), hidden.shape[1], device=z_input.device, dtype=torch.long)

    for block in wan.blocks:
        hidden = block(
            hidden,
            e=e0,
            seq_lens=seq_lens,
            grid_sizes=grid_sizes,
            freqs=wan.freqs,
            context=context,
            context_lens=None,
        )
    pred = wan.head(hidden, e)
    out = torch.stack(wan.unpatchify(pred, grid_sizes), dim=0)
    return out.reshape(batch, views, *out.shape[1:])


def test_wan_multiview_decoder_init_and_shapes() -> None:
    decoder = WanMultiViewDecoder(TinyWanTransformer(num_blocks=4, dim=64, num_heads=4), num_views=6)
    z_input = torch.randn(2, 6, 16, 5, 12, 12)
    plucker = torch.randn(2, 6, 5, 6, 6, 6)
    out = decoder(
        z_input=z_input,
        per_view_timestep=torch.rand(2, 6),
        text_emb=torch.randn(2, 8, 4096),
        text_mask=torch.ones(2, 8, dtype=torch.bool),
        plucker=plucker,
        view_ids=torch.arange(6),
    )

    assert out["velocity_pred"].shape == (2, 6, 16, 5, 12, 12)
    assert out["vis_logits"].shape == (2, 6, 5, 1, 6, 6)


def test_wan_multiview_decoder_trainable_param_count_formula() -> None:
    dim = 5120
    rank = 32
    cross_view_layers = 6
    blocks = 40
    num_views = 6

    lora_params = 4 * blocks * (dim * rank + rank * dim)
    plucker_params = (6 * 256 + 256) + (256 * dim + dim)
    cam_id_params = num_views * dim
    cva_params_per_layer = (4 * dim * dim) + (dim + 1) + (2 * dim)
    visibility_params = dim + 1 + 2 * dim
    total = lora_params + plucker_params + cam_id_params + (cross_view_layers * cva_params_per_layer) + visibility_params

    assert 0.5e9 <= total <= 2e9


def test_wan_multiview_decoder_zero_init_matches_vanilla_wan() -> None:
    torch.manual_seed(0)
    vanilla = TinyWanTransformer(num_blocks=4, dim=64, num_heads=4)
    decoder = WanMultiViewDecoder(deepcopy(vanilla), num_views=6)

    z_input = torch.randn(1, 6, 16, 5, 12, 12)
    per_view_timestep = torch.rand(1, 6)
    text_emb = torch.randn(1, 8, 4096)
    text_mask = torch.ones(1, 8, dtype=torch.bool)
    plucker = torch.randn(1, 6, 5, 6, 6, 6)

    expected = _run_vanilla_multiview(vanilla, z_input, per_view_timestep, text_emb, text_mask)
    actual = decoder(
        z_input=z_input,
        per_view_timestep=per_view_timestep,
        text_emb=text_emb,
        text_mask=text_mask,
        plucker=plucker,
        view_ids=torch.arange(6),
    )["velocity_pred"]

    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("gradient_checkpointing", [False, True])
def test_wan_multiview_decoder_small_forward(gradient_checkpointing: bool) -> None:
    decoder = WanMultiViewDecoder(TinyWanTransformer(num_blocks=4, dim=64, num_heads=4), num_views=6)
    if gradient_checkpointing:
        decoder.enable_gradient_checkpointing()
        decoder.train()

    z_input = torch.randn(1, 6, 16, 5, 12, 12, requires_grad=gradient_checkpointing)
    out = decoder(
        z_input=z_input,
        per_view_timestep=torch.rand(1, 6),
        text_emb=torch.randn(1, 8, 4096),
        text_mask=torch.ones(1, 8, dtype=torch.bool),
        plucker=torch.randn(1, 6, 5, 6, 6, 6),
        view_ids=torch.arange(6),
    )
    assert out["velocity_pred"].shape == (1, 6, 16, 5, 12, 12)
