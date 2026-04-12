from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class PerceiverCrossAttention(nn.Module):
    def __init__(
        self,
        dim: int = 5120,
        num_heads: int = 40,
        head_dim: int = 128,
        cross_kv_dim: int = 5120,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.inner = num_heads * head_dim
        self.dropout = dropout

        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(cross_kv_dim)
        self.to_q = nn.Linear(dim, self.inner, bias=False)
        self.to_k = nn.Linear(cross_kv_dim, self.inner, bias=False)
        self.to_v = nn.Linear(cross_kv_dim, self.inner, bias=False)
        self.to_out = nn.Linear(self.inner, dim)
        nn.init.normal_(self.to_out.weight, std=1e-4)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, hidden: torch.Tensor, bev_tokens: torch.Tensor) -> torch.Tensor:
        batch = hidden.shape[0]
        kv = bev_tokens.reshape(batch, -1, bev_tokens.shape[-1])

        q = self.to_q(self.norm_q(hidden))
        k = self.to_k(self.norm_kv(kv))
        v = self.to_v(self.norm_kv(kv))

        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout)
        out = rearrange(out, "b h s d -> b s (h d)")
        return self.to_out(out)
