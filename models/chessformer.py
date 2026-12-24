"""Chessformer-style encoder: 64 square tokens + Geometric Attention Bias.

Replaces the conv body (stem + 4 residual blocks) of BoardPolicyNet with an
encoder-only transformer over the 64 board squares, following Chessformer
(arXiv:2605.19091, sections 3.1-3.3):

  * tokens: the 8x8 plane stack at each square is projected to d_model by a
    1x1 conv; each token is a board square (row = 7-rank, col = file).
  * each layer: multi-head self-attention with Geometric Attention Bias
    (GAB) added to the dot-product logits, then a 2-layer MLP (residual).
  * GAB: a compressed representation of the whole board (flatten all tokens
    -> linear d1 -> linear d2 + GELU + LayerNorm -> linear h*d3 -> GELU +
    LayerNorm, reshaped [h, d3]) dynamically mixes d3 shared 64x64 bias
    templates (parameters `gab_template [h, d3, 64, 64]`) into a per-head
    64x64 bias added to the attention logits before softmax.
  * a final LayerNorm over token features feeds the policy head.

Output of `encode` is the same [B, C, 8, 8] map the conv body produced, so
any policy head (the M2 MLP head with square readout, or the fromto head)
works unchanged.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class GAB(nn.Module):
    """Geometric Attention Bias generator (Chessformer section 3.2).

    Variants (`mode`):
      "gab"      dynamic: board -> mix weights over d_tmpl templates
      "relative" static 2-D relative bias (15x15 per head, as the paper's
                 relative-bias baseline) broadcast over the 8x8 board
      "absolute" static per-head learned 64x64 absolute bias
    """

    def __init__(self, d_model, n_heads, d_tmpl=32, gen_size=32, pool=False,
                 mode="gab"):
        super().__init__()
        self.n_heads = n_heads
        self.d_tmpl = d_tmpl
        self.mode = mode
        if mode == "relative":
            # 2-D relative position bias f(rank_diff, file_diff), -7..7
            self.rel = nn.Parameter(torch.zeros(n_heads, 15, 15))
        elif mode == "absolute":
            self.abs = nn.Parameter(torch.zeros(n_heads, 64, 64))
        if mode == "gab":
            if pool:
                self.pool = True
                in_dim = d_model
            else:
                self.pool = False
                in_dim = 64 * 8  # 64 tokens compressed per square to d1=8 first
                self.proj = nn.Linear(d_model, 8)
            self.sm1 = nn.Linear(in_dim, gen_size)
            self.sm2 = nn.Linear(gen_size, n_heads * d_tmpl)
            self.ln1 = nn.LayerNorm(gen_size)
            self.ln2 = nn.LayerNorm(n_heads * d_tmpl)
            # shared bias templates, mixed per head by the generated mix weights
            self.template = nn.Parameter(torch.randn(n_heads, d_tmpl, 64, 64) / math.sqrt(d_tmpl))

    def forward(self, x):
        # x [B, 64, d_model] -> bias [B, h, 64, 64]
        B = x.shape[0]
        if self.mode == "relative":
            idx = torch.arange(64)
            dr = (idx // 8)[:, None] - (idx // 8)[None, :] + 7   # [64,64]
            df = (idx % 8)[:, None] - (idx % 8)[None, :] + 7
            bias = self.rel[:, dr, df].unsqueeze(0).expand(B, -1, -1, -1)
            return bias
        if self.mode == "absolute":
            return self.abs.unsqueeze(0).expand(B, -1, -1, -1)
        if self.pool:
            z = x.mean(dim=1)  # [B, d_model]
        else:
            z = self.proj(x).reshape(x.shape[0], -1)  # [B, 64*8]
        z = self.ln1(self.sm1(z))
        z = self.ln2(self.sm2(F.gelu(z))).view(x.shape[0], self.n_heads, self.d_tmpl)
        # [B, h, d3] x [h, d3, 64, 64] -> [B, h, 64, 64]
        bias = torch.einsum("bhd,hdpq->bhpq", z, self.template)
        return bias


class SquareAttnLayer(nn.Module):
    def __init__(self, d_model, n_heads, mlp_dim=None, gab_mode="gab"):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d_model // n_heads
        assert self.hd * n_heads == d_model
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        mlp_dim = mlp_dim or 2 * d_model
        self.mlp = nn.Sequential(nn.Linear(d_model, mlp_dim), nn.GELU(),
                                 nn.Linear(mlp_dim, d_model))
        self.gab = GAB(d_model, n_heads, mode=gab_mode)

    def forward(self, x):
        # x [B, 64, D]
        B, N, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, N, 3, self.n_heads, self.hd)
        q, k, v = qkv.unbind(dim=2)                       # each [B,N,H,hd]
        q = q.permute(0, 2, 1, 3)                          # [B,H,N,hd]
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        logits = torch.matmul(q, k.transpose(-1, -2)) * (self.hd ** -0.5)
        logits = logits + self.gab(x)
        att = logits.softmax(dim=-1)
        out = torch.matmul(att, v).permute(0, 2, 1, 3).reshape(B, N, D)
        x = x + self.proj(out)
        x = x + self.mlp(self.ln2(x))
        return x


class SquareTransformer(nn.Module):
    """64 square tokens -> d_model, L attention layers with GAB, [B,C,8,8]."""

    def __init__(self, n_planes, d_model=128, n_heads=4, layers=4, mlp_dim=256,
                 gab_mode="gab"):
        super().__init__()
        self.d_model = d_model
        self.in_proj = nn.Conv2d(n_planes, d_model, 1)  # per-square token embed
        self.layers = nn.ModuleList([SquareAttnLayer(d_model, n_heads, mlp_dim,
                                                     gab_mode=gab_mode)
                                     for _ in range(layers)])
        self.out_ln = nn.LayerNorm(d_model)

    def encode_tokens(self, planes):
        t = self.in_proj(planes).flatten(2).transpose(1, 2)  # [B, 64, D]
        for layer in self.layers:
            t = layer(t)
        return self.out_ln(t)                                # [B, 64, D]

    def encode_board(self, planes):
        t = self.encode_tokens(planes)
        B, _N, D = t.shape
        return t.transpose(1, 2).reshape(B, D, 8, 8)          # [B, D, 8, 8]
