"""Human move-probability models behind one portable interface.

The engine only ever asks one question about its move-probability model:

    probs = model.predict_moves(context)     # dict[uci -> float], sum 1

Everything that turns a position into a probability map (the legacy
per-phase `MoveScorer` chain + `AlterMoveProbNN`, or a single policy net such
as the M2 policy head from the offline research workspace) lives behind this
contract, so models can be swapped by changing one constant or constructor
argument and never by touching the engine:

    engine = Engine()                                    # legacy baseline
    engine = Engine(prob_model="policy_m2_mixed.pt")     # a policy checkpoint
    engine = Engine(prob_model=PolicyNetProbModel(path))

Contract
--------
`MoveContext` carries everything the engine knows about the current
position: the board, the previous boards (history), the side to move, clocks,
mood, and optionally the already-computed Stockfish eval. A model that does
not need some of it simply ignores it.

`predict(context)` returns a dict of UCI move strings (board orientation,
the same orientation `get_human_move` consumes) to non-negative floats. The
result may be a partial map over legal moves (the legacy scorer truncates at
top 100); `predict_moves(context)` normalises to sum 1 and sorts descending.

`includes_adjust`: True when the model's output already includes the legacy
`adjust_human_prob` probability tempering (the legacy path applies it after
the scorer blend). False means the engine should apply it afterwards, which
is what any model that produces an un-tempered raw distribution wants. A
direct policy net models the full distribution and leaves it at False too,
but there is nothing left to temper: it goes straight to the engine as-is
(`needs_adjust` is decided by the model class, see PolicyNetProbModel).
"""
import os
import time
from dataclasses import dataclass, field

import chess

# ---------------------------------------------------------------------------
# Contract
# ---------------------------------------------------------------------------

@dataclass
class MoveContext:
    """All information a probability model may use about the current position."""

    board: chess.Board
    prev_board: object = None          # chess.Board or None
    prev_prev_board: object = None     # chess.Board or None
    game_phase: str = None
    hist: object = None                # list of move dicts oldest -> newest (M2)
    rep_count: int = 0                 # prior occurrences of current position
    side: bool = None                  # engine.input_info["side"] (chess.WHITE/BLACK)
    mood: str = "confident"
    self_clock_times: object = None
    opp_clock_times: object = None
    self_initial_time: float = None
    opp_initial_time: float = None
    pieces_left: int = None            # occupied squares on `board`
    stockfish_eval_cp: object = None   # side-to-move eval, mate=2500 clipped, or None
    mate_threat: object = None         # None = not probed; bool = precomputed answer
    log: object = None                 # engine.log (LegacyLoggerAdapter) or None
    extra: dict = field(default_factory=dict)


class ProbModel:
    """Base class for a human move-probability model.

    Two entry points:

      predict(context)        raw distribution from the model
      predict_moves(context)  what the engine consumes: predict, then if
                              `apply_adjust` is set the legacy tempering
                              (apply_adjust), then `post_process`, then
                              normalised to sum 1 and sorted descending

    A model that wants the engine's time-pressure tempering sets
    `apply_adjust = True`. A model that replaces the whole pipeline (like
    PolicyNetProbModel) leaves it False.
    """

    name = "prob-model"
    apply_adjust = False

    def predict(self, context: MoveContext):
        raise NotImplementedError

    def post_process(self, context: MoveContext, move_dic):
        """Optional second stage applied after adjust (e.g. an alteration
        net). The default is the identity: the distribution is final."""
        return move_dic

    def predict_moves(self, context: MoveContext):
        probs = self.predict(context)
        if self.apply_adjust:
            probs = apply_adjust(context, probs)
        probs = self.post_process(context, probs)
        total = sum(probs.values())
        if total <= 0:
            return {}
        return {k: v / total for k, v in
                sorted(probs.items(), key=lambda kv: kv[1], reverse=True)}

    def prior_distribution(self, context: MoveContext):
        """The "un-altered" human distribution used by the engine's
        human-prior tie-breaker (`compute_human_prior_adjustments`: the
        winning-position log-probability nudge over shortlisted moves).

        Default: the model's final distribution (predict_moves). A model
        with an explicit pre-process "raw" stage overrides this (the legacy
        model returns its blend + adjust distribution, pre-alteration).
        """
        return self.predict_moves(context)

    def distributions(self, context: MoveContext):
        """Return (final_distribution, prior_distribution) in one pass.

        Default: a single predict_moves call serves as both. Models whose
        prior differs from the final (the legacy model: raw -> alter)
        override this so the model is only run once per move.
        """
        probs = self.predict_moves(context)
        return probs, probs

    def predict_many(self, contexts):
        """Batch hook. Default is a loop; models with batching can override."""
        return [self.predict_moves(c) for c in contexts]

    def describe(self):
        return self.name

    def warmup(self):
        """Optional: load / compile everything before the first live call."""
        return

    def close(self):
        """Optional: release resources (Engine.close_engines calls this)."""
        return


# ---------------------------------------------------------------------------
# adjust_human_prob, context-driven (shared by the legacy path)
# ---------------------------------------------------------------------------

def apply_adjust(ctx: MoveContext, move_dic):
    """adjust_human_prob, driven by the context rather than an Engine.

    Same arithmetic as engine_components.human_move_logic.adjust_human_prob:
    clip probabilities, temper by hurry-ness (own clock), few pieces left,
    and a large winning eval, then renormalise.
    """
    import numpy as np
    board = ctx.board
    power_factor = 1.0
    eps = 10 ** (-10)
    out = {k: np.clip(v, eps, 1 - eps) for k, v in move_dic.items()}
    if ctx.mood == "hurry":
        own_time = max(ctx.self_clock_times[-1], 1) if ctx.self_clock_times else 1
        initial_time = ctx.self_initial_time
        power_factor *= np.sqrt(initial_time / own_time)
    pieces_left = ctx.pieces_left
    if pieces_left is None:
        pieces_left = len(list(chess.SquareSet(board.occupied)))
    if pieces_left <= 18:
        power_factor *= (19 - pieces_left) / 5
    eval_ = ctx.stockfish_eval_cp
    if eval_ is not None and eval_ > 500:
        power_factor *= (eval_ - 100) / 400
    out = {k: v ** (1 / power_factor) for k, v in out.items()}
    total = sum(out.values()) + eps
    return {k: v / total for k, v in out.items()}


# ---------------------------------------------------------------------------
# The legacy production path (phase blend of MoveScorers + AlterMoveProbNN)
# ---------------------------------------------------------------------------

class LegacyProbModel(ProbModel):
    """The original production path, preserved bit-for-bit.

    predict      : phase-weighted blend of the four MoveScorers (with the
                   mate-threat defensive_tactics override), un-tempered
    post_process : adjust_human_prob then AlterMoveProbNN.forward_numpy,
                   exactly the old get_human_probabilities + alter sequence

    The legacy internals (`scorers`, `alter_model`) stay exposed so existing
    tools/tests that reached into `engine.human_scorers` /
    `engine.move_prob_altering_model` keep working.
    """

    name = "legacy"
    apply_adjust = False

    def __init__(self, stockfish_engine=None):
        import torch

        from common.constants import (
            ALTER_MOVE_PROB_WEIGHTS_PTH,
            MOVE_FROM_WEIGHTS_END_PTH,
            MOVE_FROM_WEIGHTS_MID_PTH,
            MOVE_FROM_WEIGHTS_OP_PTH,
            MOVE_FROM_WEIGHTS_TACTICS_PTH,
            MOVE_TO_WEIGHTS_END_PTH,
            MOVE_TO_WEIGHTS_MID_PTH,
            MOVE_TO_WEIGHTS_OP_PTH,
            MOVE_TO_WEIGHTS_TACTICS_PTH,
        )
        from common.platform_compat import REPO_ROOT
        from models.alter_move_prob_nn import AlterMoveProbNN
        from models.models import MoveScorer

        self._torch = torch
        self._stockfish_engine = stockfish_engine

        def _p(path):
            return path if os.path.isabs(path) else os.path.join(str(REPO_ROOT), path)

        self.scorers = {
            "opening": MoveScorer(_p(MOVE_FROM_WEIGHTS_OP_PTH), _p(MOVE_TO_WEIGHTS_OP_PTH)),
            "midgame": MoveScorer(_p(MOVE_FROM_WEIGHTS_MID_PTH), _p(MOVE_TO_WEIGHTS_MID_PTH)),
            "endgame": MoveScorer(_p(MOVE_FROM_WEIGHTS_END_PTH), _p(MOVE_TO_WEIGHTS_END_PTH)),
            "defensive_tactics": MoveScorer(_p(MOVE_FROM_WEIGHTS_TACTICS_PTH),
                                             _p(MOVE_TO_WEIGHTS_TACTICS_PTH)),
        }
        self.alter_model = AlterMoveProbNN()
        self.alter_model.load_state_dict(
            torch.load(_p(ALTER_MOVE_PROB_WEIGHTS_PTH), weights_only=True))
        self.alter_model.eval()
        self.alter_model.load_params_dict()

    @property
    def human_scorers(self):
        """Alias for `scorers` (kept for tools/tests reading the old name)."""
        return self.scorers

    @property
    def move_prob_altering_model(self):
        """Alias for `alter_model` (kept for tools/tests reading the old name)."""
        return self.alter_model

    def set_stockfish_engine(self, engine):
        """Engine handle used for the mate-threat probe (is_under_mate_threat)."""
        self._stockfish_engine = engine

    @staticmethod
    def _scorer_move_dic(scorer, board):
        """Raw NN move distribution from one MoveScorer, keyed by uci in
        `board`'s own orientation, normalised to sum to 1."""
        from common.utils import flip_uci
        if board.turn == chess.WHITE:
            dummy_board = board.copy()
        else:
            dummy_board = board.mirror()
        _, nn_top_move_dic = scorer.get_move_dic(dummy_board, san=False, top=100)
        if board.turn == chess.BLACK:
            nn_top_move_dic = {flip_uci(k): v for k, v in nn_top_move_dic.items()}
        total = sum(nn_top_move_dic.values())
        return {k: v / total for k, v in nn_top_move_dic.items()}

    def predict(self, ctx: MoveContext):
        """Phase-weighted blend of the four MoveScorers (the old
        get_human_probabilities up to, but not including, adjust)."""
        from common.board_information import is_under_mate_threat, phase_weights
        board = ctx.board
        log = ctx.log
        if log is not None:
            log += "Getting human probabilities. \n"
        mate_threat = ctx.mate_threat
        if mate_threat is None:
            mate_threat = is_under_mate_threat(board, board.turn,
                                               engine=self._stockfish_engine)
        if mate_threat:
            weights = {"defensive_tactics": 1.0}
            if log is not None:
                log += "Using defensive tactics model. \n"
        else:
            weights = phase_weights(board, hard_phase=ctx.game_phase)
            if log is not None:
                if len(weights) == 1:
                    log += f"Using {next(iter(weights))} model. \n"
                else:
                    log += "Using blended phase models: {} \n".format(
                        ", ".join(f"{ph} {w:.3f}"
                                  for ph, w in sorted(weights.items())))
        if len(weights) == 1:
            nn_top_move_dic = self._scorer_move_dic(
                self.scorers[next(iter(weights))], board)
        else:
            per_phase = {ph: self._scorer_move_dic(self.scorers[ph], board)
                         for ph in weights}
            all_ucis = set().union(*per_phase.values())
            nn_top_move_dic = {
                uci: sum(w * per_phase[ph].get(uci, 0.0) for ph, w in weights.items())
                for uci in all_ucis
            }
            total = sum(nn_top_move_dic.values())
            nn_top_move_dic = {k: v / total for k, v in
                               sorted(nn_top_move_dic.items(),
                                      key=lambda kv: kv[1], reverse=True)}
        if log is not None:
            log += "Move_dic before alteration: {} \n".format(
                {board.san(chess.Move.from_uci(k)): round(v, 5)
                 for k, v in nn_top_move_dic.items()})
        return nn_top_move_dic

    @staticmethod
    def _adjusted(ctx: MoveContext, move_dic):
        """Legacy adjust_human_prob with its log line."""
        out = apply_adjust(ctx, move_dic)
        if ctx.log is not None:
            ctx.log += "Move_dic after normalising alteration: {} \n".format(
                {ctx.board.san(chess.Move.from_uci(k)): round(v, 5)
                 for k, v in out.items()})
        return out

    def predict_raw(self, ctx: MoveContext):
        """Legacy get_human_probabilities: blend + adjust (no alteration)."""
        return self._adjusted(ctx, self.predict(ctx))

    def prior_distribution(self, ctx: MoveContext):
        """The old get_human_probabilities output: blend + adjust, before
        the AlterMoveProbNN stage (the human-prior tie-breaker's input)."""
        return self.predict_raw(ctx)

    def distributions(self, ctx: MoveContext):
        """(final, prior) in one pass: blend + adjust once, then alter."""
        prior = self.predict_raw(ctx)
        return self._normalise(self._alter(ctx, prior)), prior

    def predict_moves(self, ctx: MoveContext):
        """Full legacy chain: blend -> adjust (predict_raw) -> alter."""
        return self._normalise(self._alter(ctx, self.predict_raw(ctx)))

    @staticmethod
    def _normalise(move_dic):
        total = sum(move_dic.values())
        if total <= 0:
            return {}
        return {k: v / total for k, v in
                sorted(move_dic.items(), key=lambda kv: kv[1], reverse=True)}

    def _alter(self, ctx: MoveContext, move_dic):
        start = time.time()
        altered, log_str = self.alter_model.forward_numpy(
            move_dic, ctx.board, ctx.prev_board, ctx.prev_prev_board)
        if ctx.log is not None:
            ctx.log += log_str
            ctx.log += f"Time taken for move prob alteration: {time.time() - start} seconds \n"
        return altered

    def post_process(self, ctx: MoveContext, move_dic):
        """AlterMoveProbNN.forward_numpy on an already-adjusted distribution.

        Matches the old alter_move_prob_nn(raw_from_get_human_probabilities):
        the input is the get_human_probabilities output (blend + adjust), so
        no adjust is applied here.
        """
        return self._alter(ctx, move_dic)

    def describe(self):
        return "legacy (4 MoveScorers + AlterMoveProbNN)"


# ---------------------------------------------------------------------------
# Direct policy net (encoding v2, history planes; models/policy_net.py)
# ---------------------------------------------------------------------------

class PolicyNetProbModel(ProbModel):
    """M1/M2 policy net: position -> probability over legal moves in one pass.

    The checkpoint carries its own config (planes, channels, blocks, history
    lookback, previous-board count), so any checkpoint trained in the
    research workspace can be dropped into models/model_weights/ and named
    here. No per-phase scorers and no AlterMoveProbNN step: the network
    models the whole distribution.
    """

    name = "policy-net"
    apply_adjust = False

    def __init__(self, weights_path=None, device="cpu"):
        from models.infer import PolicyModel
        if weights_path is not None and not os.path.isabs(weights_path):
            weights_path = resolve_weights(weights_path)
        self.weights_path = weights_path
        self.device = device
        self.model = PolicyModel(weights_path, device=device)

    @property
    def uses_history(self):
        """True when the checkpoint needs the recent move list / prev boards."""
        return bool(getattr(self.model, "use_history", False)
                    or getattr(self.model, "prev_board_count", 0) > 0)

    def predict(self, ctx: MoveContext):
        if not self.uses_history:
            # A history-less checkpoint needs neither the move list nor the
            # previous boards; never depend on the engine having built them.
            return self.model(ctx.board)
        hist = ctx.hist
        if hist is None:
            hist = ctx.extra.get("history") if ctx.extra else None
        if hist is None:
            hist = history_from_prev_boards(ctx.board, ctx.prev_board, ctx.prev_prev_board)
        return self.model(ctx.board, ctx.prev_board, ctx.prev_prev_board,
                          hist=hist)

    def describe(self):
        return "policy-net {}".format(os.path.basename(self.weights_path or "?"))


def history_from_prev_boards(board, prev_board, prev_prev_board=None):
    """Best-effort M2 move-history dicts (oldest -> newest) when the engine
    has no explicit move list: reconstruct the last move from prev_board and
    the one before from prev_prev_board.

    For M2 history planes these two recent moves matter most; older moves
    are left zero (the encoder treats missing history as zero planes).
    When the board carries its own move stack (the engine builds
    current_board by pushing the move list in state.update_info), the
    actual last move and its capture flag are known exactly; on a board
    without a stack the move is found by diffing the two boards.
    """
    if prev_board is None:
        return []
    from models.history import move_dict

    moves = []
    if board.move_stack:
        try:
            prev_exact = board.copy()
            lm_exact = prev_exact.pop()
        except IndexError:
            lm_exact = None
        if lm_exact is not None and prev_exact.board_fen() == prev_board.board_fen():
            moves.insert(0, move_dict(prev_exact, lm_exact))
    if not moves:
        from models.infer import last_move_between
        lm, _cap = last_move_between(prev_board.copy(), board.copy())
        if lm is not None:
            moves.insert(0, move_dict(prev_board.copy(), lm))
    if prev_prev_board is not None and prev_board.move_stack:
        try:
            prev_exact = prev_board.copy()
            lm2 = prev_exact.pop()
        except IndexError:
            lm2 = None
        if lm2 is not None and prev_exact.board_fen() == prev_prev_board.board_fen():
            moves.insert(0, move_dict(prev_exact, lm2))
    return moves


def position_history_from_fens(board, board_fens):
    """Build M2 move-dict history by walking a suffix of FENs forward.

    `board_fens` is a list of FENs ordered oldest -> newest ending at least
    at `board`. From the FENs we can replay moves to get detailed move
    dicts (piece, captured, ep, promo) for every step; we keep the last
    `HISTORY_LEN` moves before `board`.
    """
    import chess

    from models.history import HISTORY_LEN, move_dict
    if not board_fens:
        return []
    try:
        start = chess.Board(board_fens[0])
    except ValueError:
        return []
    # Walk FEN[i] -> FEN[i+1] by trying legal moves from FEN[i] and keeping
    # the one whose board placement matches FEN[i+1]. board_fen() is used
    # because the FENs a scraper hands over may not carry consistent move
    # clocks. Any step that cannot be matched stops the reconstruction (the
    # earlier moves already collected are still valid history).
    moves = []
    for nxt_fen in board_fens[1:]:
        try:
            nxt = chess.Board(nxt_fen)
        except ValueError:
            break
        found = None
        for mv in start.legal_moves:
            b2 = start.copy()
            b2.push(mv)
            if b2.board_fen() == nxt.board_fen():
                found = mv
                break
        if found is None:
            break
        moves.append(move_dict(start, found))
        start = nxt
    return moves[-HISTORY_LEN:] if len(moves) > HISTORY_LEN else moves


# ---------------------------------------------------------------------------
# Registry: name / path -> model
# ---------------------------------------------------------------------------

def resolve_weights(spec):
    """Resolve a weights name to an absolute path under models/model_weights/.

    Accepts an absolute path, a path relative to the repo root, or a bare
    filename that exists in models/model_weights/ (or cwd).
    """
    from common.platform_compat import REPO_ROOT
    if spec is None:
        return None
    if os.path.isabs(spec):
        return spec
    root = str(REPO_ROOT)
    candidates = [
        spec,
        os.path.join(root, spec),
        os.path.join(root, "models", "model_weights", spec),
    ]
    for cand in candidates:
        if os.path.isfile(cand):
            return os.path.abspath(cand)
    return os.path.join(root, spec)


def build_prob_model(kind="legacy", weights_path=None, device="cpu",
                     stockfish_engine=None):
    """Build a probability model from a config-friendly spec.

    kind:
      "legacy" / None / "baseline"    -> LegacyProbModel
      "policy" / "policy-net"         -> PolicyNetProbModel(weights_path)
      a path or bare filename ending in ".pt" (or an existing file)
                                      -> PolicyNetProbModel(kind)
      an existing ProbModel instance  -> returned unchanged
      a ProbModel subclass            -> instantiated
    """
    if isinstance(kind, ProbModel):
        return kind
    if isinstance(kind, type) and issubclass(kind, ProbModel):
        return kind()
    if kind in (None, "legacy", "baseline"):
        return LegacyProbModel(stockfish_engine=stockfish_engine)
    if isinstance(kind, str) and (kind.endswith((".pt", ".pth")) or os.path.isfile(kind)):
        path = weights_path if weights_path is not None else resolve_weights(kind)
        return PolicyNetProbModel(path, device=device)
    if kind in ("policy", "policy-net", "policy_net"):
        return PolicyNetProbModel(resolve_weights(weights_path), device=device)
    raise ValueError(f"unknown prob model: {kind!r}")
