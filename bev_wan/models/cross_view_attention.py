from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


ADJACENT_VIEW_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),  # front <-> front_left
    (0, 2),  # front <-> front_right
    (1, 3),  # front_left <-> rear_left
    (3, 5),  # rear_left <-> rear
    (5, 4),  # rear <-> rear_right
    (4, 2),  # rear_right <-> front_right
)


def pairwise_ray_distance(plucker: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Compute a numerically safe Plucker ray distance surrogate."""
    if plucker.ndim != 3 or plucker.shape[-1] != 6:
        raise ValueError(f"plucker must have shape (B, S, 6), got {tuple(plucker.shape)}")

    dirs = F.normalize(plucker[..., :3].float(), dim=-1, eps=eps)
    moments = plucker[..., 3:].float()

    cross_term = torch.matmul(dirs, moments.transpose(-1, -2))
    numerator = (cross_term + cross_term.transpose(-1, -2)).abs()

    dir_dot = torch.matmul(dirs, dirs.transpose(-1, -2)).clamp(min=-1.0, max=1.0)
    denom = torch.sqrt((1.0 - dir_dot.square()).clamp_min(0.0) + eps)
    return numerator / denom


def pairwise_ray_distance_between(
    query_plucker: torch.Tensor,
    key_plucker: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Compute Plucker ray distance for asymmetric query/key token sets."""
    if query_plucker.ndim != 3 or query_plucker.shape[-1] != 6:
        raise ValueError(f"query_plucker must have shape (B, Sq, 6), got {tuple(query_plucker.shape)}")
    if key_plucker.ndim != 3 or key_plucker.shape[-1] != 6:
        raise ValueError(f"key_plucker must have shape (B, Sk, 6), got {tuple(key_plucker.shape)}")
    if query_plucker.shape[0] != key_plucker.shape[0]:
        raise ValueError("query_plucker and key_plucker must have matching batch dimensions")

    query_dirs = F.normalize(query_plucker[..., :3].float(), dim=-1, eps=eps)
    key_dirs = F.normalize(key_plucker[..., :3].float(), dim=-1, eps=eps)
    query_moments = query_plucker[..., 3:].float()
    key_moments = key_plucker[..., 3:].float()

    numerator = (
        torch.matmul(query_dirs, key_moments.transpose(-1, -2))
        + torch.matmul(query_moments, key_dirs.transpose(-1, -2))
    ).abs()

    dir_dot = torch.matmul(query_dirs, key_dirs.transpose(-1, -2)).clamp(min=-1.0, max=1.0)
    denom = torch.sqrt((1.0 - dir_dot.square()).clamp_min(0.0) + eps)
    return numerator / denom


class CrossViewAttention(nn.Module):
    def __init__(
        self,
        dim: int = 5120,
        num_heads: int = 40,
        view_edges: tuple[tuple[int, int], ...] | None = None,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads
        self.view_edges = tuple(ADJACENT_VIEW_EDGES if view_edges is None else view_edges)

        self.norm = nn.LayerNorm(self.dim)
        self.to_q = nn.Linear(self.dim, self.dim, bias=False)
        self.to_k = nn.Linear(self.dim, self.dim, bias=False)
        self.to_v = nn.Linear(self.dim, self.dim, bias=False)
        self.to_out = nn.Linear(self.dim, self.dim)
        nn.init.zeros_(self.to_out.weight)
        nn.init.zeros_(self.to_out.bias)

        self.alpha = nn.Parameter(torch.ones(()))

    def forward(
        self,
        hidden: torch.Tensor,
        plucker: torch.Tensor,
        num_views: int,
        spatial_per_time: int,
        temporal: int,
    ) -> torch.Tensor:
        if hidden.ndim != 3 or hidden.shape[-1] != self.dim:
            raise ValueError(f"hidden must have shape (B*V, S, {self.dim}), got {tuple(hidden.shape)}")
        if plucker.shape != (*hidden.shape[:2], 6):
            raise ValueError(
                "plucker must have shape (B*V, S, 6), "
                f"got {tuple(plucker.shape)} for hidden {tuple(hidden.shape)}",
            )
        if hidden.shape[1] != temporal * spatial_per_time:
            raise ValueError("hidden sequence length must equal temporal * spatial_per_time")
        if hidden.shape[0] % num_views != 0:
            raise ValueError("hidden batch dimension must be divisible by num_views")
        for view_a, view_b in self.view_edges:
            if view_a < 0 or view_b < 0 or view_a >= num_views or view_b >= num_views:
                raise ValueError(f"view edge {(view_a, view_b)} is invalid for num_views={num_views}")

        batch = hidden.shape[0] // num_views
        bt = batch * temporal

        hidden_bvts = hidden.reshape(batch, num_views, temporal, spatial_per_time, self.dim)
        plucker_bvts = plucker.reshape(batch, num_views, temporal, spatial_per_time, 6)

        normed = self.norm(hidden_bvts)
        q = self.to_q(normed).view(batch, num_views, temporal, spatial_per_time, self.num_heads, self.head_dim)
        k = self.to_k(normed).view(batch, num_views, temporal, spatial_per_time, self.num_heads, self.head_dim)
        v = self.to_v(normed).view(batch, num_views, temporal, spatial_per_time, self.num_heads, self.head_dim)
        q = q.permute(0, 1, 2, 4, 3, 5).contiguous()
        k = k.permute(0, 1, 2, 4, 3, 5).contiguous()
        v = v.permute(0, 1, 2, 4, 3, 5).contiguous()

        out_accum = hidden_bvts.new_zeros(batch, num_views, temporal, spatial_per_time, self.dim)
        degree = hidden_bvts.new_zeros(num_views)

        def _directed_delta(query_view: int, key_view: int) -> torch.Tensor:
            q_edge = q[:, query_view].reshape(bt, self.num_heads, spatial_per_time, self.head_dim)
            k_edge = k[:, key_view].reshape(bt, self.num_heads, spatial_per_time, self.head_dim)
            v_edge = v[:, key_view].reshape(bt, self.num_heads, spatial_per_time, self.head_dim)
            query_plucker = plucker_bvts[:, query_view].reshape(bt, spatial_per_time, 6)
            key_plucker = plucker_bvts[:, key_view].reshape(bt, spatial_per_time, 6)
            bias = -self.alpha.float() * pairwise_ray_distance_between(query_plucker, key_plucker)
            attn = F.scaled_dot_product_attention(
                q_edge,
                k_edge,
                v_edge,
                attn_mask=bias[:, None].to(dtype=q_edge.dtype),
                dropout_p=0.0,
                scale=1.0 / math.sqrt(self.head_dim),
            )
            return attn.transpose(1, 2).reshape(batch, temporal, spatial_per_time, self.dim)

        for view_a, view_b in self.view_edges:
            out_accum[:, view_a] = out_accum[:, view_a] + _directed_delta(view_a, view_b)
            out_accum[:, view_b] = out_accum[:, view_b] + _directed_delta(view_b, view_a)
            degree[view_a] += 1.0
            degree[view_b] += 1.0

        degree = degree.clamp_min(1.0).view(1, num_views, 1, 1, 1)
        out = out_accum / degree
        out = self.to_out(out)
        return out.reshape(hidden.shape[0], hidden.shape[1], self.dim)
