"""Query-based attention pooling: a single learnable query vector attends over
a variable-length set of embeddings and returns one pooled embedding. Used at
every level of the hierarchy (slice->series, series->view-type, view-type->
study-per-group) instead of an order-sensitive LSTM/GRU/Transformer -- slice
order and spacing aren't consistent across sites, so an aggregator that
doesn't assume order is the right fit.
"""
import math

import torch
import torch.nn as nn


class AttentionPool(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.query = nn.Parameter(torch.randn(dim) * (dim ** -0.5))

    def forward(self, h, mask=None):
        """
        h: (..., S, d)
        mask: optional (..., S) bool, True = valid position. Masked-out
            positions get -inf score so they contribute exactly 0 weight --
            this is how missing views/series are excluded rather than
            zero-imputed into the pool.
        Returns: (..., d)
        """
        scores = (h @ self.query) / math.sqrt(self.dim)  # (..., S)
        if mask is not None:
            scores = scores.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        return (attn.unsqueeze(-1) * h).sum(dim=-2)

    def pool_list(self, tensors):
        """Convenience for the common unbatched case: list[Tensor(d,)] or a
        single Tensor(S, d) -> Tensor(d,). Used for slice->series and
        series->view pooling where S varies per call and batching isn't worth it.
        """
        if isinstance(tensors, (list, tuple)):
            h = torch.stack(tensors, dim=0)
        else:
            h = tensors
        return self.forward(h)
