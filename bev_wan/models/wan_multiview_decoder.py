from __future__ import annotations

from contextlib import nullcontext

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from .cam_id_embed import CamIDEmbed, PluckerMLP
from .cross_view_attention import CrossViewAttention
from .visibility_head import VisibilityHead
from .wan_lora import inject_lora_into_wan


def _sinusoidal_embedding_1d(dim: int, position: torch.Tensor) -> torch.Tensor:
    half = dim // 2
    freq = torch.pow(10000, -torch.arange(half, device=position.device, dtype=position.dtype) / max(half, 1))
    sinusoid = torch.outer(position, freq)
    return torch.cat([torch.cos(sinusoid), torch.sin(sinusoid)], dim=1)


def _resolve_attr(obj: object, *names: str) -> int:
    for name in names:
        if hasattr(obj, name):
            return int(getattr(obj, name))
    raise AttributeError(f"could not resolve any of {names!r} from {type(obj).__name__}")


class WanMultiViewDecoder(nn.Module):
    ADJACENT_VIEW_EDGES = (
        (0, 1),  # front <-> front_left
        (0, 2),  # front <-> front_right
        (1, 3),  # front_left <-> rear_left
        (3, 5),  # rear_left <-> rear
        (5, 4),  # rear <-> rear_right
        (4, 2),  # rear_right <-> front_right
    )
    CROSS_VIEW_INSERT_AT = (5, 11, 17, 23, 29, 35)
    VISIBILITY_HEAD_AFTER_BLOCK = 28
    LORA_RANK = 32
    LORA_ALPHA = 16

    def __init__(
        self,
        wan_transformer: nn.Module,
        num_views: int = 6,
        plucker_dim: int = 6,
        view_edges: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        super().__init__()
        self.num_views = int(num_views)
        self.plucker_dim = int(plucker_dim)
        self.view_edges = tuple(self.ADJACENT_VIEW_EDGES if view_edges is None else view_edges)
        self.gradient_checkpointing = False
        self.activation_cpu_offload = False
        self.activation_cpu_offload_pin_memory = True

        self.lora_params = inject_lora_into_wan(
            wan_transformer,
            rank=self.LORA_RANK,
            alpha=self.LORA_ALPHA,
        )
        self.wan = wan_transformer

        wan_dim = int(getattr(wan_transformer, "dim", _resolve_attr(wan_transformer.config, "hidden_size", "dim")))
        wan_num_heads = _resolve_attr(wan_transformer.config, "num_attention_heads", "num_heads")

        self.plucker_mlp = PluckerMLP(in_dim=plucker_dim, out_dim=wan_dim)
        self.cam_id_embed = CamIDEmbed(num_views=num_views, dim=wan_dim)
        nn.init.zeros_(self.cam_id_embed.embedding.weight)
        self.cross_view_blocks = nn.ModuleList(
            [
                CrossViewAttention(dim=wan_dim, num_heads=wan_num_heads, view_edges=self.view_edges)
                for _ in self.CROSS_VIEW_INSERT_AT
            ]
        )
        self.visibility_head = VisibilityHead(in_dim=wan_dim)

    def enable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = True

    def disable_gradient_checkpointing(self) -> None:
        self.gradient_checkpointing = False

    def enable_activation_cpu_offload(self, pin_memory: bool = True) -> None:
        self.activation_cpu_offload = True
        self.activation_cpu_offload_pin_memory = bool(pin_memory)

    def disable_activation_cpu_offload(self) -> None:
        self.activation_cpu_offload = False

    def _checkpoint_context(self, device: torch.device):
        if self.activation_cpu_offload and device.type == "cuda":
            return torch.autograd.graph.save_on_cpu(
                pin_memory=self.activation_cpu_offload_pin_memory,
                device_type=device.type,
            )
        return nullcontext()

    def _patchify(self, z_input: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.wan.patch_embedding(z_input)
        grid_sizes = torch.tensor(hidden.shape[2:], device=z_input.device, dtype=torch.long)
        hidden = hidden.flatten(2).transpose(1, 2)
        batch = z_input.shape[0]
        seq_lens = torch.full((batch,), hidden.shape[1], device=z_input.device, dtype=torch.long)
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

    def _prepare_context(
        self,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor | None,
        num_views: int,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        context = self.wan.text_embedding(text_emb) if hasattr(self.wan, "text_embedding") else text_emb
        context = context[:, None].expand(-1, num_views, -1, -1).reshape(
            text_emb.shape[0] * num_views,
            text_emb.shape[1],
            context.shape[-1],
        )
        context_lens = None
        if text_mask is not None:
            context_lens = text_mask.sum(dim=1).long()
            context_lens = context_lens[:, None].expand(-1, num_views).reshape(-1)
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
        z_input: torch.Tensor,
        per_view_timestep: torch.Tensor,
        text_emb: torch.Tensor,
        text_mask: torch.Tensor,
        plucker: torch.Tensor,
        view_ids: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch, num_views = z_input.shape[:2]
        if num_views != self.num_views:
            raise ValueError(f"expected {self.num_views} views, got {num_views}")

        z_flat = z_input.reshape(batch * num_views, *z_input.shape[2:])
        hidden, seq_lens, grid_sizes = self._patchify(z_flat)
        temporal, h_tokens, w_tokens = [int(v) for v in grid_sizes[0].tolist()]
        spatial_per_time = h_tokens * w_tokens

        per_view_flat = per_view_timestep.reshape(batch * num_views)
        e, e0 = self._prepare_time(per_view_flat)
        context, context_lens = self._prepare_context(text_emb, text_mask, num_views)
        freqs = self._prepare_freqs(z_input.device)

        plucker_tokens = (
            plucker.permute(0, 1, 2, 4, 5, 3)
            .reshape(batch * num_views, temporal * spatial_per_time, self.plucker_dim)
            .to(device=hidden.device, dtype=hidden.dtype)
        )
        hidden = hidden + self.plucker_mlp(plucker_tokens)

        cam_emb = self.cam_id_embed(view_ids)
        cam_emb = cam_emb[None].expand(batch, -1, -1).reshape(batch * num_views, -1)
        hidden = hidden + cam_emb.to(device=hidden.device, dtype=hidden.dtype).unsqueeze(1)

        vis_logits: torch.Tensor | None = None
        cross_view_idx = 0
        for block_idx, block in enumerate(self.wan.blocks):
            block_ref = block

            def _run_block(hidden_states: torch.Tensor, block_module=block_ref) -> torch.Tensor:
                return block_module(
                    hidden_states,
                    e=e0,
                    seq_lens=seq_lens,
                    grid_sizes=grid_sizes,
                    freqs=freqs,
                    context=context,
                    context_lens=context_lens,
                )

            if self.gradient_checkpointing and self.training and hidden.requires_grad:
                with self._checkpoint_context(hidden.device):
                    hidden = checkpoint(_run_block, hidden, use_reentrant=False)
            else:
                hidden = _run_block(hidden)

            if block_idx in self.CROSS_VIEW_INSERT_AT:
                cross_view_module = self.cross_view_blocks[cross_view_idx]

                def _run_cross_view(hidden_states: torch.Tensor, cross_view_block=cross_view_module) -> torch.Tensor:
                    return cross_view_block(
                        hidden_states,
                        plucker_tokens,
                        num_views=num_views,
                        spatial_per_time=spatial_per_time,
                        temporal=temporal,
                    )

                if self.gradient_checkpointing and self.training and hidden.requires_grad:
                    hidden = hidden + checkpoint(_run_cross_view, hidden, use_reentrant=False)
                else:
                    hidden = hidden + _run_cross_view(hidden)
                cross_view_idx += 1

            if block_idx == self.VISIBILITY_HEAD_AFTER_BLOCK:
                vis_logits = self.visibility_head(hidden)

        pred = self.wan.head(hidden, e)
        velocity_pred = torch.stack(self.wan.unpatchify(pred, grid_sizes), dim=0)
        velocity_pred = velocity_pred.reshape(batch, num_views, *velocity_pred.shape[1:])

        if vis_logits is None:
            vis_logits = self.visibility_head(hidden)
        vis_logits = vis_logits.reshape(batch, num_views, temporal, h_tokens, w_tokens, 1)
        vis_logits = vis_logits.permute(0, 1, 2, 5, 3, 4).contiguous()

        return {
            "velocity_pred": velocity_pred,
            "vis_logits": vis_logits,
        }
