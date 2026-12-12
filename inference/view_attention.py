"""Self-attention over the ordered slice views of one sample."""

import torch
from torch import nn


class ViewAttention(nn.Module):
    def __init__(self, dim: int, n_views: int):
        super().__init__()
        heads = min(8, dim)
        while dim % heads:
            heads -= 1
        self.norm = nn.LayerNorm(dim)
        self.position = nn.Parameter(torch.empty(n_views, dim))
        nn.init.trunc_normal_(self.position, std=0.02)
        self.attention = nn.MultiheadAttention(dim, heads, batch_first=True)
        # Warm-start from the original logits and learn the residual in training.
        nn.init.zeros_(self.attention.out_proj.weight)
        nn.init.zeros_(self.attention.out_proj.bias)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Mix (batch, views, features) with full attention over the view axis."""
        values = self.norm(features)
        queries_and_keys = values + self.position.to(values.dtype)
        mixed, _ = self.attention(queries_and_keys, queries_and_keys, values, need_weights=False)
        return features + mixed
