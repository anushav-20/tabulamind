"""TabularICL: a transformer that predicts query rows from a labelled *support set* in a single forward pass.

Pipeline (see docs/ARCHITECTURE.md):

1. **Cell embedding**   every (row, feature) cell -> d-dim vector. Numeric cells: ``value * w_slot + b_slot``;
                         categorical cells: embedding table lookup + slot embedding.
2. **Feature attention** self-attention across the features of one row -> models feature interactions.
3. **Row pooling**       learned-query attention pooling -> one vector per row.
4. **Label injection**   support rows add their label embedding; query rows add a learned "unknown" token.
5. **Row attention**     every row attends to the *support* rows only (queries never see each other or their own label).
6. **Head**              logits over up to ``max_classes`` classes (unused classes are masked).

Pretrained on synthetic tasks (``prior.py``) so that at inference no gradient step is needed.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    max_features: int = 16
    max_classes: int = 10
    max_cardinality: int = 16
    d_model: int = 48
    n_heads: int = 4
    n_feature_layers: int = 1
    n_row_layers: int = 3
    ff_mult: int = 2
    dropout: float = 0.0


class MHA(nn.Module):
    """Multi-head attention with plain ``nn.Linear`` projections (so LoRA / quantization / pruning can target them)."""

    def __init__(self, d: int, h: int, dropout: float = 0.0):
        super().__init__()
        assert d % h == 0
        self.h, self.dh, self.dropout = h, d // h, dropout
        self.q, self.k, self.v, self.o = (nn.Linear(d, d) for _ in range(4))
        self.last_attn: torch.Tensor | None = None
        self.store_attn = False

    def forward(self, xq: torch.Tensor, xkv: torch.Tensor, key_mask: torch.Tensor | None = None) -> torch.Tensor:
        """key_mask: bool (batch, k_len), True = may be attended."""
        b, tq, d = xq.shape
        tk = xkv.shape[1]
        q = self.q(xq).view(b, tq, self.h, self.dh).transpose(1, 2)
        k = self.k(xkv).view(b, tk, self.h, self.dh).transpose(1, 2)
        v = self.v(xkv).view(b, tk, self.h, self.dh).transpose(1, 2)
        mask = key_mask[:, None, None, :] if key_mask is not None else None
        if self.store_attn:
            s = (q @ k.transpose(-1, -2)) / math.sqrt(self.dh)
            if mask is not None:
                s = s.masked_fill(~mask, float("-inf"))
            a = s.softmax(-1)
            self.last_attn = a.detach()
            out = F.dropout(a, self.dropout, self.training) @ v
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=self.dropout if self.training else 0.0)
        return self.o(out.transpose(1, 2).reshape(b, tq, d))


class Layer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        d = cfg.d_model
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = MHA(d, cfg.n_heads, cfg.dropout)
        self.ff = nn.Sequential(nn.Linear(d, cfg.ff_mult * d), nn.GELU(), nn.Dropout(cfg.dropout), nn.Linear(cfg.ff_mult * d, d))

    def forward(self, x, kv=None, key_mask=None):
        h = self.n1(x)
        x = x + self.attn(h, h if kv is None else self.n1(kv), key_mask)
        return x + self.ff(self.n2(x))


class TabularICL(nn.Module):
    def __init__(self, cfg: ModelConfig | None = None):
        super().__init__()
        self.cfg = cfg or ModelConfig()
        c, d = self.cfg, self.cfg.d_model
        self.num_w = nn.Parameter(torch.randn(c.max_features, d) * 0.5)
        self.num_b = nn.Parameter(torch.zeros(c.max_features, d))
        self.slot = nn.Parameter(torch.randn(c.max_features, d) * 0.1)
        self.cat_emb = nn.Embedding(c.max_cardinality + 1, d)  # index 0 reserved for "missing"
        self.feature_layers = nn.ModuleList(Layer(c) for _ in range(c.n_feature_layers))
        self.pool_q = nn.Parameter(torch.randn(1, 1, d) * 0.1)
        self.pool = MHA(d, c.n_heads)
        self.pool_norm = nn.LayerNorm(d)
        self.label_emb = nn.Embedding(c.max_classes + 1, d)  # last index = "unknown" (query rows)
        self.row_layers = nn.ModuleList(Layer(c) for _ in range(c.n_row_layers))
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, c.max_classes)

    # ----------------------------------------------------------- encoders
    def encode_rows(self, x: torch.Tensor, feat_mask: torch.Tensor, x_cat: torch.Tensor | None = None, cat_mask: torch.Tensor | None = None):
        """x: (B, N, F) standardized numerics; feat_mask: (B, F) bool, True = real feature. -> (B, N, d)."""
        b, n, f = x.shape
        d = self.cfg.d_model
        cells = x.unsqueeze(-1) * self.num_w[:f] + self.num_b[:f]  # (B, N, F, d)
        if x_cat is not None:
            cat = self.cat_emb(x_cat.clamp(0, self.cfg.max_cardinality))
            cells = torch.where(cat_mask[:, None, :, None], cat, cells)
        cells = (cells + self.slot[:f]).reshape(b * n, f, d)
        km = feat_mask[:, None, :].expand(b, n, f).reshape(b * n, f)
        for layer in self.feature_layers:
            cells = layer(cells, key_mask=km)
        pooled = self.pool(self.pool_q.expand(b * n, 1, d), cells, km)  # attention pooling over features
        return self.pool_norm(pooled).reshape(b, n, d)

    def forward(self, x_s, y_s, x_q, feat_mask=None, n_classes=None, xc_s=None, xc_q=None, cat_mask=None) -> torch.Tensor:
        """x_s: (B, S, F), y_s: (B, S) long, x_q: (B, Q, F). Returns logits (B, Q, max_classes)."""
        b, s, f = x_s.shape
        q = x_q.shape[1]
        if feat_mask is None:
            feat_mask = torch.ones(b, f, dtype=torch.bool, device=x_s.device)
        xs = torch.cat([x_s, x_q], 1)
        xc = torch.cat([xc_s, xc_q], 1) if xc_s is not None else None
        h = self.encode_rows(xs, feat_mask, xc, cat_mask)
        unknown = torch.full((b, q), self.cfg.max_classes, dtype=torch.long, device=x_s.device)
        h = h + self.label_emb(torch.cat([y_s, unknown], 1))
        key_mask = torch.cat([torch.ones(b, s, dtype=torch.bool), torch.zeros(b, q, dtype=torch.bool)], 1).to(x_s.device)
        for layer in self.row_layers:
            h = layer(h, key_mask=key_mask)
        logits = self.head(self.out_norm(h[:, s:]))
        if n_classes is not None:
            nc = torch.as_tensor(n_classes, device=logits.device).view(-1, 1, 1)
            logits = logits.masked_fill(torch.arange(self.cfg.max_classes, device=logits.device) >= nc, -1e9)
        return logits

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def count_params(m: nn.Module, trainable_only: bool = False) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad or not trainable_only)
