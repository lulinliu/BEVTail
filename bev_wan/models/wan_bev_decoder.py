from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .cross_view_exchange import CrossViewExchange
from .perceiver_ca import PerceiverCrossAttention
from .pose_mlp import PoseMLP


def _sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    freq = torch.pow(10000, -torch.arange(half, device=position.device, dtype=position.dtype) / max(half, 1))
    sinusoid = torch.outer(position, freq)
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def _resolve_attr(obj: object, *names: str) -> int:
    for name in names:
        if hasattr(obj, name):
            value = getattr(obj, name)
            return int(value)
    raise AttributeError(f"could not resolve any of {names!r} from {type(obj).__name__}")


class WanBEVDecoder(nn.Module):
    def __init__(
        self,
        wan_transformer: nn.Module,
        num_perceiver_blocks: int = 20,
        num_exchange_blocks: int = 5,
        perceiver_insert_every: int = 2,
        exchange_insert_at: tuple[int, ...] = (7, 15, 23, 31, 39),
    ) -> None:
        super().__init__()
        self.wan = wan_transformer
        self.gradient_checkpointing = False

        if hasattr(wan_transformer, "dim"):
            wan_dim = int(getattr(wan_transformer, "dim"))
        else:
            wan_dim = _resolve_attr(wan_transformer.config, "hidden_size", "dim")
        wan_num_heads = _resolve_attr(wan_transformer.config, "num_attention_heads", "num_heads")
        if hasattr(wan_transformer.config, "attention_head_dim") or hasattr(wan_transformer.config, "head_dim"):
            wan_head_dim = _resolve_attr(wan_transformer.config, "attention_head_dim", "head_dim")
        else:
            wan_head_dim = wan_dim // wan_num_heads
        hidden_dim = min(512, wan_dim)

        self.pose_mlp = PoseMLP(in_dim=25, hidden_dim=hidden_dim, out_dim=wan_dim)
        self.perceiver_blocks = nn.ModuleList(
            [
                PerceiverCrossAttention(
                    dim=wan_dim,
                    num_heads=wan_num_heads,
                    head_dim=wan_head_dim,
                    cross_kv_dim=wan_dim,
                )
                for _ in range(num_perceiver_blocks)
            ]
        )
        self.exchange_blocks = nn.ModuleList(
            [CrossViewExchange(dim=wan_dim, num_summary_tokens=64, num_heads=8) for _ in range(num_exchange_blocks)]
        )

        total_blocks = len(wan_transformer.blocks)
        self.perceiver_at = list(range(perceiver_insert_every - 1, total_blocks, perceiver_insert_every))[
            :num_perceiver_blocks
        ]
        self.exchange_at = list(exchange_insert_at)
        assert len(self.perceiver_at) == num_perceiver_blocks
        assert all(0 <= idx < total_blocks for idx in self.exchange_at)

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False

    def _patchify(self, noisy_latents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.wan.patch_embedding(noisy_latents)
        grid_sizes = torch.tensor(hidden.shape[2:], device=noisy_latents.device, dtype=torch.long)
        hidden = hidden.flatten(2).transpose(1, 2)
        batch = noisy_latents.shape[0]
        seq_lens = torch.full((batch,), hidden.shape[1], device=noisy_latents.device, dtype=torch.long)
        grid_sizes = grid_sizes.unsqueeze(0).expand(batch, -1)
        return hidden, seq_lens, grid_sizes

    def _prepare_time(self, timesteps: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if hasattr(self.wan, "freq_dim") and hasattr(self.wan, "time_projection"):
            dim = int(getattr(self.wan, "freq_dim"))
            time_input = _sinusoidal_embedding_1d(dim, timesteps.float())
            if timesteps.device.type == "cuda":
                autocast_context = torch.cuda.amp.autocast(dtype=torch.float32)
                time_input = time_input.float()
            else:
                autocast_context = nullcontext()
                time_weight_dtype = next(self.wan.time_embedding.parameters()).dtype
                time_input = time_input.to(dtype=time_weight_dtype)
            with autocast_context:
                e = self.wan.time_embedding(time_input)
                e0 = self.wan.time_projection(e).unflatten(1, (6, e.shape[-1]))
            return e.float(), e0.float()
        e = timesteps[:, None]
        e0 = timesteps[:, None, None]
        return e, e0

    def _prepare_context(self, text_emb: torch.Tensor, text_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if hasattr(self.wan, "text_embedding"):
            context = self.wan.text_embedding(text_emb)
        else:
            context = text_emb
        context_lens = text_mask.sum(dim=1).long() if text_mask is not None else None
        return context, context_lens

    def _prepare_freqs(self, device: torch.device) -> torch.Tensor | None:
        freqs = getattr(self.wan, "freqs", None)
        if freqs is None:
            return None
        if freqs.device != device:
            freqs = freqs.to(device)
            self.wan.freqs = freqs
        return freqs

    def forward(
        self,
        noisy_latents: torch.Tensor,
        timesteps: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        bev_tokens: torch.Tensor,
        pose_25d: torch.Tensor,
    ) -> torch.Tensor:
        hidden, seq_lens, grid_sizes = self._patchify(noisy_latents)
        e, e0 = self._prepare_time(timesteps)
        context, context_lens = self._prepare_context(text_emb, text_mask)
        freqs = self._prepare_freqs(noisy_latents.device)

        pose_emb = self.pose_mlp(pose_25d)
        hidden = hidden + pose_emb.unsqueeze(1)

        perceiver_idx = 0
        exchange_idx = 0
        for block_idx, block in enumerate(self.wan.blocks):
            def _run_block(hidden_states: torch.Tensor) -> torch.Tensor:
                return block(
                    hidden_states,
                    e=e0,
                    seq_lens=seq_lens,
                    grid_sizes=grid_sizes,
                    freqs=freqs,
                    context=context,
                    context_lens=context_lens,
                )

            if self.gradient_checkpointing and self.training and hidden.requires_grad:
                hidden = checkpoint(_run_block, hidden, use_reentrant=False)
            else:
                hidden = _run_block(hidden)
            if block_idx in self.perceiver_at:
                hidden = hidden + self.perceiver_blocks[perceiver_idx](hidden, bev_tokens)
                perceiver_idx += 1
            if block_idx in self.exchange_at:
                hidden = hidden + self.exchange_blocks[exchange_idx](hidden, num_views=5)
                exchange_idx += 1

        pred = self.wan.head(hidden, e)
        unpatchified = self.wan.unpatchify(pred, grid_sizes)
        return torch.stack(unpatchified, dim=0)
