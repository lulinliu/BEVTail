from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class CrossViewExchange(nn.Module):
    def __init__(
        self,
        dim: int = 5120,
        num_summary_tokens: int = 64,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_summary_tokens = num_summary_tokens
        self.num_heads = num_heads
        self.summary_pool = nn.Linear(dim, num_summary_tokens)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)
        nn.init.normal_(self.to_out.weight, std=1e-4)
        nn.init.zeros_(self.to_out.bias)

    def forward(self, hidden: torch.Tensor, num_views: int = 5) -> torch.Tensor:
        batch_total, seq_len, dim = hidden.shape
        assert batch_total % num_views == 0
        batch = batch_total // num_views

        x = hidden.view(batch, num_views, seq_len, dim)
        weights = self.summary_pool(x).softmax(dim=2)
        summaries = torch.einsum("bvsk,bvsd->bvkd", weights, x)
        all_summaries = summaries.reshape(batch, num_views * self.num_summary_tokens, dim)

        q = self.to_q(self.norm_q(x.reshape(batch_total, seq_len, dim)))
        k = self.to_k(self.norm_kv(all_summaries))
        v = self.to_v(self.norm_kv(all_summaries))
        k = k.unsqueeze(1).expand(batch, num_views, -1, -1).reshape(batch_total, -1, dim)
        v = v.unsqueeze(1).expand(batch, num_views, -1, -1).reshape(batch_total, -1, dim)

        q = rearrange(q, "b s (h d) -> b h s d", h=self.num_heads)
        k = rearrange(k, "b s (h d) -> b h s d", h=self.num_heads)
        v = rearrange(v, "b s (h d) -> b h s d", h=self.num_heads)

        out = F.scaled_dot_product_attention(q, k, v)
        out = rearrange(out, "b h s d -> b s (h d)")
        return self.to_out(out)
