#!/usr/bin/env python3
"""M1 / M1.1 model: board CNN policy head over legal moves.

Input:
  planes  [B, C, 8, 8]   encoding v2 board planes
  feats   [B, n_max, F]  per-legal-move features (padded to n_max)
  mask    [B, n_max]     bool, True for real moves

Output: per-move logits [B, n_max] (softmax over legal moves is applied by
the loss / consumer).

M1 architecture:
  * 4 residual conv blocks, 64 channels (3x3), ReLU, on the 8x8 board planes.
  * global board embedding h_board = concat(avgpool, maxpool) -> 128.
  * move encoder: linear(feats) -> 64 -> ReLU -> 64.
  * score = out(concat(move_enc, h_board, move_enc_proj * h_board)).

M1.1 adds a from/to-square readout from the conv feature map: the conv
vector at the move's from-square and at its to-square is looked up and fed
to the scorer, so the head sees "what is on the board at this square"
directly instead of only the global pooled board vector.
  * square_readout: Linear(2 * channels -> 128) -> ReLU on
    concat(conv[:, from], conv[:, to]).
  * score = out(concat(move_enc, h_board, move_proj * h_board, sq_readout)).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 3, padding=1)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1)

    def forward(self, x):
        return F.relu(x + self.conv2(F.relu(self.conv1(x))))


# ---- AlphaZero-style move planes (73) -------------------------------------
# Canonical orientation: side to move is white (rank 0 = white's home rank).
# Plane index from a move's geometry (dr, df in canonical square coords):
#   0..55  queen-like: 8 directions x distance 1..7
#          dirs in order: N, NE, E, SE, S, SW, W, NW
#   56..63 knight moves (see _KNIGHT_ORDER)
#   64..72 underpromotions: 3 types (N, B, R) x 3 dirs (push, capture right,
#          capture left); queen promotion uses the queen-like plane.
# The value at [plane, from-row, from-col] is the move's logit.
QUEEN_DIRS = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
_KNIGHT_ORDER = [(2, 1), (2, -1), (-2, 1), (-2, -1),
                 (1, 2), (1, -2), (-1, 2), (-1, -2)]
NUM_MOVE_PLANES = 56 + 8 + 9  # 73


def move_plane_indices(feats):
    """From the per-move feature tensor [B, N, F] derive, for every move:
      plane [B, N] int64 in 0..72
      from_pos [B, N] int64 flat plane position (7 - rank) * 8 + file
    The from/to squares are read from the one-hot blocks 0:64 and 64:128,
    underpromotion type from the promotion one-hot (141:145).
    Padded (masked) moves have all-zero features and get index 0 harmlessly.
    """
    from_sq = feats[:, :, 0:64].argmax(dim=-1)       # [B,N]
    to_sq = feats[:, :, 64:128].argmax(dim=-1)       # [B,N]
    fr = from_sq // 8
    ff = from_sq % 8
    tr = to_sq // 8
    tf = to_sq % 8
    dr = tr - fr
    df = tf - ff
    plane = torch.zeros_like(from_sq)

    # queen-like moves (dr==0 or df==0 or |dr|==|df|)
    abs_dr = dr.abs()
    abs_df = df.abs()
    dist = torch.maximum(abs_dr, abs_df).clamp(min=1)
    dir_idx = torch.zeros_like(from_sq)
    dir_idx = torch.where((dr > 0) & (df == 0), torch.tensor(0, device=dr.device), dir_idx)
    dir_idx = torch.where((dr > 0) & (df > 0), torch.tensor(1, device=dr.device), dir_idx)
    dir_idx = torch.where((dr == 0) & (df > 0), torch.tensor(2, device=dr.device), dir_idx)
    dir_idx = torch.where((dr < 0) & (df > 0), torch.tensor(3, device=dr.device), dir_idx)
    dir_idx = torch.where((dr < 0) & (df == 0), torch.tensor(4, device=dr.device), dir_idx)
    dir_idx = torch.where((dr < 0) & (df < 0), torch.tensor(5, device=dr.device), dir_idx)
    dir_idx = torch.where((dr == 0) & (df < 0), torch.tensor(6, device=dr.device), dir_idx)
    dir_idx = torch.where((dr > 0) & (df < 0), torch.tensor(7, device=dr.device), dir_idx)
    qlike = (dr == 0) | (df == 0) | (abs_dr == abs_df)
    plane = torch.where(qlike, dir_idx * 7 + (dist - 1), plane)

    # knight moves
    for ki, (kdr, kdf) in enumerate(_KNIGHT_ORDER):
        is_k = (dr == kdr) & (df == kdf)
        plane = torch.where(is_k, torch.tensor(56 + ki, device=dr.device), plane)

    # underpromotions (promotion flag at 140, one-hot type at 141..144:
    # N=2, B=3, R=4, Q=5 -> underpromo index 0..2 for N,B,R)
    promo_flag = feats[:, :, 140] > 0.5
    promo_type = feats[:, :, 141:145].argmax(dim=-1) + 2
    under = promo_flag & (promo_type < 5)
    promo_dir = torch.zeros_like(from_sq)
    promo_dir = torch.where(df > 0, torch.tensor(1, device=df.device), promo_dir)
    promo_dir = torch.where(df < 0, torch.tensor(2, device=df.device), promo_dir)
    up_plane = 64 + (promo_type - 2) * 3 + promo_dir
    plane = torch.where(under, up_plane, plane)

    from_pos = (7 - fr) * 8 + ff
    return plane, from_pos


class BoardPolicyNet(nn.Module):
    def __init__(self, n_planes, move_feat_dim, channels=64, blocks=4,
                 move_hidden=64, head_hidden=64, square_readout=False,
                 move_feat_from_dim=64, move_feat_to_dim=64,
                 head_type="mlp", attn_heads=4, attn_dim=64,
                 body="cnn", tr_layers=4, tr_heads=4, tr_mlp=None,
                 tr_gab="gab", tr_rating_dim=0):
        """head_type:
             "mlp"       M1/M1.1 per-move feature MLP head (default)
             "plane"     AlphaZero-style 73-plane move conv head only
             "plane_mlp" plane head logits + the MLP head logits
             "fromto"    Chessformer-style source-destination attention head
                         (64 from queries x 64 to keys -> 64x64 move logits)
             "fromto_mlp" fromto logits + the MLP head logits
        body:
             "cnn"       conv stem + residual blocks (M1/M2, default)
             "transformer" 64 square tokens + GAB attention layers (Chessformer);
                           `channels` is the token width d_model, `tr_layers`
                           the number of layers, `tr_heads` the attention heads
             tr_rating_dim > 0: add two rating soft-embedding tokens (player
                           to move, opponent) to the transformer sequence
                           (Chessformer 4.2); forward gets rating/opp_rating
        """
        super().__init__()
        self.head_type = head_type
        self.body = body
        self.square_readout = square_readout
        self.move_feat_from_dim = move_feat_from_dim
        self.move_feat_to_dim = move_feat_to_dim
        if body == "transformer":
            from chessformer import SquareTransformer
            self.stem = None
            self.blocks = nn.ModuleList()
            self.transformer = SquareTransformer(
                n_planes, d_model=channels, n_heads=tr_heads,
                layers=tr_layers, mlp_dim=tr_mlp or 2 * channels,
                gab_mode=tr_gab, rating_dim=tr_rating_dim)
        else:
            self.transformer = None
            self.stem = nn.Conv2d(n_planes, channels, 3, padding=1)
            self.blocks = nn.ModuleList([ResBlock(channels) for _ in range(blocks)])
        if head_type in ("plane", "plane_mlp"):
            self.move_plane_conv = nn.Conv2d(channels, NUM_MOVE_PLANES, 3, padding=1)
        if head_type in ("fromto", "fromto_mlp"):
            # From-to attention head (Chessformer 3.3): per-head query/key
            # projections of the 64 square vectors, scaled dot product gives
            # one from->to logit per head and square pair, heads are summed.
            self.attn_heads = attn_heads
            self.attn_dim = attn_dim
            self.fq = nn.Linear(channels, attn_heads * attn_dim)
            self.fk = nn.Linear(channels, attn_heads * attn_dim)
            self.fscale = attn_dim ** -0.5
            # promotions: a bias per (promo piece, to-square) added to the
            # traversal logit (Chessformer A.3); promo type 2..5 -> 0..3
            self.promo_bias = nn.Linear(channels, 4)
        if head_type in ("mlp", "plane_mlp", "fromto_mlp"):
            self.board_embed = nn.Sequential(
                nn.Linear(2 * channels, 128), nn.ReLU())
            self.move_enc = nn.Sequential(
                nn.Linear(move_feat_dim, move_hidden), nn.ReLU(),
                nn.Linear(move_hidden, move_hidden), nn.ReLU())
            # project the move embedding to the board embedding width so the
            # elementwise interaction term is defined
            self.move_proj = nn.Linear(move_hidden, 128)
            head_in = 128 + move_hidden + 128
            if square_readout:
                self.sq_readout = nn.Sequential(
                    nn.Linear(2 * channels, 128), nn.ReLU())
                head_in += 128
            self.head = nn.Sequential(
                nn.Linear(head_in, head_hidden), nn.ReLU(),
                nn.Linear(head_hidden, 1))

    def encode_board(self, planes, rating=None, opp_rating=None):
        if self.body == "transformer":
            return self.transformer.encode_board(
                planes, rating=rating, opp_rating=opp_rating)  # [B, D, 8, 8]
        x = F.relu(self.stem(planes))
        for blk in self.blocks:
            x = blk(x)
        return x  # [B, C, 8, 8]

    def forward(self, planes, feats, mask, rating=None, opp_rating=None):
        # planes [B,C,8,8], feats [B,N,F], mask [B,N]; rating/opp_rating [B]
        # (only used when the transformer was built with tr_rating_dim > 0)
        B, N, _ = feats.shape
        x = self.encode_board(planes, rating=rating, opp_rating=opp_rating)
        logits = None
        if self.head_type in ("plane", "plane_mlp"):
            mp = self.move_plane_conv(x)                   # [B,73,8,8]
            plane_idx, from_pos = move_plane_indices(feats)  # [B,N]
            mp_flat = mp.flatten(2)                        # [B,73,64]
            idx = (plane_idx * 64 + from_pos).reshape(B, 1, N)
            # gather over the flattened (plane, position) dim
            logits = torch.gather(mp_flat.reshape(B, -1), 1,
                                  idx.reshape(B, N))       # [B,N]
        if self.head_type in ("fromto", "fromto_mlp"):
            # x [B, C, 8, 8] -> tokens [B, 64, C]; row 0 of the plane is rank
            # 8 = flat index 0..7, matching the one-hot square encoding below.
            tok = x.flatten(2).transpose(1, 2)             # [B,64,C]
            Bx, _, C = tok.shape
            Hh, D = self.attn_heads, self.attn_dim
            q = self.fq(tok).view(Bx, 64, Hh, D).permute(0, 2, 1, 3)  # [B,H,64,D]
            k = self.fk(tok).view(Bx, 64, Hh, D).permute(0, 2, 1, 3)
            m64 = torch.matmul(q, k.transpose(2, 3)) * self.fscale
            m64 = m64.sum(dim=1)                           # [B,64,64] from x to
            from_sq = feats[:, :, 0:64].argmax(dim=-1).clamp(0, 63)
            to_sq = feats[:, :, 64:128].argmax(dim=-1).clamp(0, 63)
            ar = torch.arange(Bx, device=x.device).unsqueeze(1)
            ft_logits = m64[ar, from_sq, to_sq]            # [B,N]
            # promotion bias: per (promo piece, to-square) additive bias,
            # applied only to promotion moves (Chessformer A.3)
            to_tok = tok[torch.arange(Bx, device=x.device).unsqueeze(1).expand_as(to_sq), to_sq]
            pb = self.promo_bias(to_tok)                   # [B,N,4]
            pflag = feats[:, :, 140] > 0.5
            ptype = feats[:, :, 141:145].argmax(dim=-1)
            pb_sel = pb.gather(2, ptype.unsqueeze(-1)).squeeze(-1)
            ft_logits = ft_logits + torch.where(pflag, pb_sel, torch.zeros_like(pb_sel))
            logits = ft_logits
        if self.head_type in ("mlp", "plane_mlp", "fromto_mlp"):
            avg = x.mean(dim=(2, 3))
            mx = x.amax(dim=(2, 3))
            hb = self.board_embed(torch.cat([avg, mx], dim=1))  # [B,128]
            hm = self.move_enc(feats)                          # [B,N,move_hidden]
            hm_p = self.move_proj(hm)                          # [B,N,128]
            hb_rep = hb.unsqueeze(1).expand(B, N, -1)
            parts = [hm, hb_rep, hm_p * hb_rep]
            if self.square_readout:
                # move features: [from one-hot 64][to one-hot 64]...
                f_from = feats[:, :, :self.move_feat_from_dim]
                f_to = feats[:, :, self.move_feat_from_dim:
                             self.move_feat_from_dim + self.move_feat_to_dim]
                # one-hot -> square index (argmax); invalid entries are masked
                from_sq = f_from.argmax(dim=-1).clamp(0, 63)  # [B,N]
                to_sq = f_to.argmax(dim=-1).clamp(0, 63)      # [B,N]
                # feature one-hot index = python-chess square (rank*8+file);
                # plane position is row=(7-rank), col=file -> flat = (7-rank)*8+file
                rank = from_sq // 8
                file = from_sq % 8
                from_pos = (7 - rank) * 8 + file              # [B,N]
                rank = to_sq // 8
                file = to_sq % 8
                to_pos = (7 - rank) * 8 + file                # [B,N]
                flat = x.flatten(2)                           # [B,C,64]
                idx = from_pos.unsqueeze(1).expand(B, x.size(1), N)  # [B,C,N]
                v_from = flat.gather(2, idx).transpose(1, 2)  # [B,N,C]
                idx = to_pos.unsqueeze(1).expand(B, x.size(1), N)
                v_to = flat.gather(2, idx).transpose(1, 2)
                sq = self.sq_readout(torch.cat([v_from, v_to], dim=2))
                parts.append(sq)
            h = torch.cat(parts, dim=2)
            mlp_logits = self.head(h).squeeze(-1)              # [B,N]
            logits = mlp_logits if logits is None else logits + mlp_logits
        logits = logits.masked_fill(~mask, -1e9)
        return logits


def count_params(model):
    return sum(p.numel() for p in model.parameters())
