#!/usr/bin/env python3
"""Inference wrapper for the M1 policy net: board -> {uci: prob} dict.

This is the candidate-model contract used by eval/candidates.py:

    model(board, prev_board, prev_prev_board) -> dict[uci -> prob]
"""
import os
import sys

import chess
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from encoding import (encode_position, NUM_PLANES, NUM_PLANES_V2,  # noqa: E402
                      MOVE_FEATURE_DIM, MOVE_FEATURE_DIM_V2)
from policy_net import BoardPolicyNet  # noqa: E402


def canonical_idx(i):
    """chess.SQUARES index for canonical square (rank 0 = white home)."""
    return i


class PolicyModel:
    def __init__(self, weights_path=None, device="cpu", channels=64, blocks=4,
                 head_type=None):
        self.device = torch.device(device)
        square_readout = None
        state = None
        config = {}
        if weights_path is not None and os.path.exists(weights_path):
            obj = torch.load(weights_path, map_location=self.device,
                             weights_only=True)
            if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], dict):
                state = obj["model"]
                config = obj.get("config", {}) or {}
            else:
                state = obj
        def _infer_from_state(state, channels, blocks, square_readout, head_type):
            pin_aware = False
            move_feat_dim = MOVE_FEATURE_DIM_V2
            if state is not None:
                w = state.get("move_enc.0.weight")
                if w is not None:
                    move_feat_dim = int(w.shape[1])
                    pin_aware = (move_feat_dim == MOVE_FEATURE_DIM)
            if square_readout is None:
                square_readout = state is not None and any(
                    k.startswith("sq_readout.") for k in state)
            if state is not None:
                has_plane = any(k.startswith("move_plane_conv.") for k in state)
                has_mlp = any(k.startswith("head.") for k in state)
                if has_plane and has_mlp:
                    head_type = "plane_mlp"
                elif has_plane:
                    head_type = "plane"
            n_base = NUM_PLANES if pin_aware else NUM_PLANES_V2
            n_planes = n_base
            use_history = False
            hist_len = None
            prev_board_count = 0
            if state is not None:
                # plane count: 34 = no history, 34 + 5k + 1 = M2 history with
                # lookback k (55 for k=4, 75 for k=8), + 12*pb for previous
                # board piece planes; v3 (pin-aware) adds 4 base planes
                stem = state.get("stem.weight")
                if stem is not None:
                    n_planes = int(stem.shape[1])
                    channels = int(stem.shape[0])
                    extra = n_planes - n_base
                    inferred = False
                    for pb in range(0, 5):
                        rest = extra - 12 * pb
                        if rest >= 1 and (rest - 1) % 5 == 0:
                            use_history = True
                            hist_len = (rest - 1) // 5
                            prev_board_count = pb
                            inferred = True
                            break
                    if not inferred and extra > 0 and extra % 12 == 0:
                        prev_board_count = extra // 12
                block_idx = set()
                for k in state:
                    if k.startswith("blocks."):
                        block_idx.add(int(k.split(".")[1]))
                if block_idx:
                    blocks = max(block_idx) + 1
            return (n_planes, channels, blocks, square_readout, head_type,
                    use_history, hist_len, prev_board_count, pin_aware,
                    move_feat_dim)

        if square_readout is None and state is not None:
            square_readout = any(k.startswith("sq_readout.") for k in state)
        if head_type is None:
            head_type = "mlp"
        inferred = _infer_from_state(state, channels, blocks, square_readout,
                                     head_type)
        (n_planes, channels, blocks, square_readout, head_type, use_history,
         hist_len, prev_board_count, pin_aware, move_feat_dim) = inferred
        self.use_history = use_history
        self.hist_len = hist_len
        self.prev_board_count = prev_board_count
        self.pin_aware = pin_aware
        if config:
            # new format: explicit config saved alongside the weights
            n_planes = int(config.get("n_planes", n_planes))
            channels = int(config.get("channels", channels))
            blocks = int(config.get("blocks", blocks))
            square_readout = bool(config.get("square_readout", square_readout))
            head_type = config.get("head_type", head_type)
            self.use_history = bool(config.get("use_history", use_history))
            self.hist_len = config.get("hist_len", hist_len)
            self.prev_board_count = int(config.get("prev_board_count", prev_board_count))
            self.pin_aware = bool(config.get("pin_aware", False))
            move_feat_dim = int(config.get("move_feat_dim", move_feat_dim))
        self.net = BoardPolicyNet(n_planes, move_feat_dim, channels=channels,
                                  blocks=blocks, square_readout=square_readout,
                                  head_type=head_type,
                                  attn_heads=int(config.get("attn_heads", 4)),
                                  attn_dim=int(config.get("attn_dim", 64)),
                                  body=config.get("body", "cnn"),
                                  tr_layers=int(config.get("tr_layers", 4)),
                                  tr_heads=int(config.get("tr_heads", 4)),
                                  tr_mlp=config.get("tr_mlp"),
                                  tr_gab=config.get("tr_gab", "gab"),
                                  tr_rating_dim=int(config.get("tr_rating_dim", 0) or 0)).to(self.device)
        if state is not None:
            self.net.load_state_dict(state)
        self.net.eval()

    @torch.no_grad()
    def predict_dic(self, board, last_move=None, last_move_capture=False,
                    hist=None):
        need_hist = self.use_history or self.prev_board_count > 0
        # A checkpoint with history planes was trained with a move list (M2);
        # if the caller has none (e.g. a cold position), feed an all-zero
        # history rather than crashing on the plane count. Missing history is
        # exactly what the training encoder produced for the first moves of a
        # game, so the zero history is in-distribution.
        if need_hist and hist is None:
            hist = []
        planes, feats, cmoves, legal = encode_position(
            board, last_move=last_move, last_move_capture=last_move_capture,
            hist=hist if need_hist else None, hist_len=self.hist_len,
            prev_board_count=self.prev_board_count,
            history_planes_on=self.use_history, pin_aware=self.pin_aware)
        if self.net.body == "transformer":
            expected = int(self.net.transformer.in_proj.in_channels)
        else:
            expected = int(self.net.stem.in_channels)
        if planes.shape[0] != expected:
            raise RuntimeError(
                "encoding produced %d planes but the checkpoint expects %d "
                "(use_history=%s hist_len=%s prev_board_count=%s)"
                % (planes.shape[0], expected, self.use_history,
                   self.hist_len, self.prev_board_count))
        p = torch.from_numpy(planes).unsqueeze(0).to(self.device)
        f = torch.from_numpy(feats).unsqueeze(0).to(self.device)
        m = torch.ones((1, feats.shape[0]), dtype=torch.bool, device=self.device)
        logits = self.net(p, f, m)[0].cpu().numpy()
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        # cmoves are in canonical orientation; legal are in board orientation,
        # same order. Map by index.
        out = {}
        for legal_move, prob in zip(legal, probs):
            out[legal_move.uci()] = float(prob)
        return out

    def __call__(self, board, prev_board=None, prev_prev_board=None,
                 hist=None):
        last_move = None
        last_capture = False
        if prev_board is not None:
            last_move, last_capture = last_move_between(prev_board, board)
        if last_move is None and board.move_stack:
            # No previous board: the board's own move stack (python-chess
            # rebuilds it when pushing from a start FEN) still knows the last
            # move, including whether it captured (for the takeback feature).
            _prev = board.copy()
            _lm = _prev.pop()
            last_move = _lm
            last_capture = _prev.is_capture(_lm)
        return self.predict_dic(board, last_move=last_move,
                                last_move_capture=last_capture, hist=hist)


def last_move_between(prev_board, board):
    """Best-effort opponent last move from prev_board to board.

    Returns (chess.Move or None, was_capture bool). Uses the difference of
    occupied squares to propose candidates, then verifies with a push.
    """
    # candidate from-squares: empty in board, occupied in prev_board
    # candidate to-squares: occupied in board and not in prev mostly; handle
    # captures, castling, en passant, promotions by trying the legal moves
    # that match the placement when a cheap diff says it is possible.
    # Diff: squares whose piece differs.
    diff = []
    for sq in chess.SQUARES:
        if prev_board.piece_at(sq) != board.piece_at(sq):
            diff.append(sq)
    # A normal move changes 2-4 squares; castling 4; ep 3.
    if len(diff) > 6:
        return None, False
    # a move from prev_board is a candidate if its from-square and to-square
    # are among the differing squares (or, for castling/ep, within diff)
    for mv in prev_board.legal_moves:
        if mv.from_square not in diff and mv.to_square not in diff:
            continue
        b2 = prev_board.copy()
        b2.push(mv)
        if b2.board_fen() == board.board_fen():
            return mv, prev_board.is_capture(mv)
    return None, False
