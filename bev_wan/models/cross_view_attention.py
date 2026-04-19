from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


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


class CrossViewAttention(nn.Module):
    def __init__(self, dim: int = 5120, num_heads: int = 40) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.dim = int(dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.dim // self.num_heads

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

        batch = hidden.shape[0] // num_views
        seq = num_views * spatial_per_time
        bt = batch * temporal

        hidden_bt = (
            hidden.reshape(batch, num_views, temporal, spatial_per_time, self.dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(bt, seq, self.dim)
        )
        plucker_bt = (
            plucker.reshape(batch, num_views, temporal, spatial_per_time, 6)
            .permute(0, 2, 1, 3, 4)
            .reshape(bt, seq, 6)
        )

        normed = self.norm(hidden_bt)
        q = self.to_q(normed).view(bt, seq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.to_k(normed).view(bt, seq, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.to_v(normed).view(bt, seq, self.num_heads, self.head_dim).transpose(1, 2)

        bias = -self.alpha.float() * pairwise_ray_distance(plucker_bt)
        attn = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=bias[:, None].to(dtype=q.dtype),
            dropout_p=0.0,
            scale=1.0 / math.sqrt(self.head_dim),
        )
        out = attn.transpose(1, 2).reshape(bt, seq, self.dim)
        out = self.to_out(out)
        return (
            out.reshape(batch, temporal, num_views, spatial_per_time, self.dim)
            .permute(0, 2, 1, 3, 4)
            .reshape(hidden.shape[0], hidden.shape[1], self.dim)
        )
