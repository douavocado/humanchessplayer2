"""Emulates the live client's per-move decision structure without vision or
mouse hardware.

Mirrors clients/mp_original.py's run_game branches in order:

  1. queued premove fires (if legal after the opponent's actual move)
  2. ponder-dic fast paths (exact hit / safe-premove-by-chance / <10s scramble)
  3. full engine path: update_info -> _decide_resign -> make_move

Each branch returns the move plus the seconds a live Lichess game would have
charged to our clock for it. Wait formulas are the exact functions the live
client calls (common/move_timing.py); latency components come from
LatencyModel.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Optional

import chess

from common.move_timing import (
    MOVE_DELAY,
    BOOK_FAST_PATH_COMPUTE_FRACTION,
    MAX_PONDER_HIT_CHAIN,
    contingent_reaction_floor_for_move,
    ponder_response_wait,
    resign_pause,
    scramble_response_wait,
    should_skip_ponder_after_deep_think,
)
from common.search_constants import (
    FAST_PONDER_MAX_WIDTH,
    FAST_PONDER_MIN_CLOCK,
    FAST_PONDER_TIME_ALLOWED,
    FAST_PONDER_WIDTH_OFFSET,
)
from common.utils import check_safe_premove, scramble_fire_veto
from common.board_information import phase_of_game, was_move_pre_legal_before_opp

from .latency_model import LatencyModel

# A fired premove registers essentially instantly. Lichess charges effectively
# 0s (human centisecond PGNs show 36.7% of moves at exactly 0.00; the bot's own
# Lichess premove chains also leave the clock unchanged), while chess.com
# charges a tenth of a second.
PREMOVE_FIRE_SECS = 0.1
PREMOVE_FIRE_SECS_LICHESS = 0.0
PREMOVE_FIRE_SECS_CHESS_COM = 0.1


@dataclass
class MoveDecision:
    move_uci: Optional[str]     # None => resign
    charged_secs: float
    kind: str                   # premove | ponder_hit | safe_ponder |
                                # scramble | engine | resign


class SimClient:
    """One side of a simulated game, wrapping a headless Engine."""

    def __init__(self, engine, side: bool, latency: LatencyModel,
                 rng: random.Random, quickness: float,
                 initial_time: float, rating: int, opp_rating: int,
                 site: str = "lichess"):
        self.engine = engine
        self.site = (site or "lichess").strip().lower()
        self.premove_fire_secs = (
            PREMOVE_FIRE_SECS_CHESS_COM
            if self.site == "chess_com" else PREMOVE_FIRE_SECS_LICHESS
        )
        self.side = side
        self.latency = latency
        self.rng = rng
        self.quickness = quickness
        self.initial_time = float(initial_time)
        self.rating = rating
        self.opp_rating = opp_rating
        self.ponder_dic: dict = {}
        self.queued_premove: Optional[str] = None
        self.cursor_square: Optional[int] = None
        self.prev_move_secs: Optional[float] = None
        self._ponder_chain_len: int = 0
        self._consecutive_premoves: int = 0

    def new_game(self):
        self.ponder_dic = {}
        self.queued_premove = None
        self.cursor_square = None
        self.prev_move_secs = None
        self._ponder_chain_len = 0
        self._consecutive_premoves = 0

    # ------------------------------------------------------------- helpers
    def _gesture(self, move_uci: str, own_time: float) -> float:
        move = chess.Move.from_uci(move_uci)
        secs, _ = self.latency.gesture_time(move, own_time, self.cursor_square)
        self.cursor_square = move.to_square
        return secs

    def _chain_fast_ponder(self, board: chess.Board, move_uci: str, own_time: float) -> None:
        """Brief opponent-turn quick-ponder after a fast ponder_hit so fast
        flow streaks can chain (0s -> 0s) without runaway chains collapsing
        mean move time in longer controls."""
        if self._ponder_chain_len >= MAX_PONDER_HIT_CHAIN:
            return
        if own_time <= FAST_PONDER_MIN_CLOCK:
            return
        gpw = self.engine.game_ponder_width or 0
        if gpw <= FAST_PONDER_WIDTH_OFFSET:
            return
        mv = chess.Move.from_uci(move_uci)
        if mv not in board.legal_moves:
            return
        after = board.copy()
        after.push(mv)
        if after.outcome() is not None:
            return
        fast_width = min(gpw - FAST_PONDER_WIDTH_OFFSET, FAST_PONDER_MAX_WIDTH)
        pdic = self.engine.stockfish_ponder(
            after, FAST_PONDER_TIME_ALLOWED, fast_width, use_ponder=True
        )
        if pdic:
            for idx, (bfen, resp_uci) in enumerate(pdic.items()):
                self.ponder_dic[bfen] = {
                    "move": resp_uci,
                    "premove": None,
                    "primary": (idx == 0),
                }

    def _apply_contingent_floor(
        self,
        board: chess.Board,
        fens: list[str],
        last_moves: list[str],
        move_uci: str,
        own_time: float,
        total_secs: float,
        *,
        is_primary_ponder: bool = False,
        opp_blundered: bool = False,
    ) -> float:
        """Clamp ``total_secs`` up to the contingent reaction floor when
        ``move_uci`` depends on an unpredictable opponent move."""
        prev_board = chess.Board(fens[-2]) if len(fens) >= 2 else None
        prev_prev_board = chess.Board(fens[-3]) if len(fens) >= 3 else None
        floor_secs, _ = contingent_reaction_floor_for_move(
            board,
            move_uci,
            own_time,
            self.initial_time,
            prev_board=prev_board,
            prev_prev_board=prev_prev_board,
            last_moves=last_moves,
            is_primary_ponder=is_primary_ponder,
            opp_blundered=opp_blundered,
            rng=self.rng,
        )
        if floor_secs is not None and total_secs < floor_secs:
            return floor_secs
        return total_secs

    def _try_ponder_fast_paths(self, board: chess.Board, fens: list[str],
                               last_moves: list[str],
                               own_time: float) -> Optional[tuple[MoveDecision, bool]]:
        """The PONDER_DIC branches of run_game, in the live client's order.

        Returns ``(MoveDecision, is_primary_ponder)`` or ``None``.
        """
        board_fen = board.board_fen()
        opp_hint = last_moves[-1] if last_moves else None
        if own_time > 10:
            entry = self.ponder_dic.get(board_fen)
            if entry is not None:
                resp_move = chess.Move.from_uci(entry["move"])
                is_capture = resp_move in board.legal_moves and board.is_capture(resp_move)
                if not is_capture and should_skip_ponder_after_deep_think(
                    self.prev_move_secs, self.initial_time, self.rng
                ):
                    return None
                wait = ponder_response_wait(self.initial_time, self.quickness,
                                            self.rng,
                                            pace_sf=self.engine.ponder_pace_sf,
                                            prev_move_secs=self.prev_move_secs)
                self.queued_premove = entry.get("premove")
                self._chain_fast_ponder(board, entry["move"], own_time)
                self._ponder_chain_len += 1
                return (
                    MoveDecision(entry["move"],
                                 wait + self._gesture(entry["move"], own_time),
                                 "ponder_hit"),
                    bool(entry.get("primary", False)),
                )
            if len(fens) >= 2 and self.ponder_dic:
                last_uci = list(self.ponder_dic.values())[-1]["move"]
                move_obj = chess.Move.from_uci(last_uci)
                dummy = board.copy()
                dummy.turn = self.side
                if move_obj in dummy.legal_moves:
                    last_board = chess.Board(fens[-2])
                    if (
                        last_board.turn != self.side
                        and last_board.color_at(move_obj.from_square) == self.side
                        and check_safe_premove(last_board, last_uci)
                    ):
                        prob = math.sqrt(1 / self.initial_time)
                        if self.initial_time < 200 and self.rng.random() < prob:
                            wait = ponder_response_wait(self.initial_time,
                                                        self.quickness, self.rng,
                                                        pace_sf=self.engine.ponder_pace_sf,
                                                        prev_move_secs=self.prev_move_secs)
                            return (
                                MoveDecision(
                                    last_uci,
                                    wait + self._gesture(last_uci, own_time),
                                    "safe_ponder"),
                                False,
                            )
        elif len(fens) >= 2 and self.ponder_dic:
            last_board = chess.Board(fens[-2])
            dummy = board.copy()
            dummy.turn = self.side
            # Exact ponder hit first (mirrors the live client): the
            # opponent played the prepared-for move, so fire the prepared
            # reply. Quality scramble instants come from preparation --
            # humans' sub-10s instants are their safest bucket, the bot's
            # blind stale fires were its worst.
            entry = self.ponder_dic.get(board_fen)
            if entry is not None and \
                    chess.Move.from_uci(entry["move"]) in dummy.legal_moves:
                wait = scramble_response_wait(self.rng)
                self.queued_premove = entry.get("premove")
                return (
                    MoveDecision(
                        entry["move"],
                        wait + self._gesture(entry["move"], own_time),
                        "scramble_hit"),
                    bool(entry.get("primary", False)),
                )
            # Fire eagerness and hang-blindness both follow this game's
            # character: a snappy game fires more stale moves, a low-skill
            # game doesn't check where they land (skill-gated veto -- an
            # unconditional veto collapsed the blunder tail to 0.37x human).
            # Filter out stale moves that only just became legal because of the
            # opponent's move so blind fires genuinely behave like late premoves.
            prob = (30 - own_time) / 50 * (self.engine.game_scramble_fire_sf or 1.0)
            veto_p = self.engine.scramble_veto_p
            candidates = [
                chess.Move.from_uci(e["move"])
                for e in list(self.ponder_dic.values())[-10:]
                if chess.Move.from_uci(e["move"]) in dummy.legal_moves
                and was_move_pre_legal_before_opp(
                    last_board, dummy, e["move"], opp_move_uci=opp_hint
                )
            ]
            for move_obj in candidates:
                if check_safe_premove(last_board, move_obj.uci()) or \
                        (self.rng.random() < prob
                         and not (self.rng.random() < veto_p
                                  and scramble_fire_veto(dummy, move_obj.uci()))):
                    wait = scramble_response_wait(self.rng)
                    return (
                        MoveDecision(
                            move_obj.uci(),
                            wait + self._gesture(move_obj.uci(), own_time),
                            "scramble"),
                        False,
                    )
        return None

    # ---------------------------------------------------------------- main
    def decide(self, board: chess.Board, fens: list[str],
               last_moves: list[str], self_clocks: list[float],
               opp_clocks: list[float]) -> MoveDecision:
        """Choose this side's move for the current position and the seconds
        a live game would charge for it."""
        own_time = self_clocks[-1]

        # 1. A queued premove fires the instant the opponent's move lands.
        if self.queued_premove is not None:
            premove = self.queued_premove
            self.queued_premove = None
            pm_move = chess.Move.from_uci(premove)
            if pm_move in board.legal_moves:
                self._consecutive_premoves += 1
                self.cursor_square = pm_move.to_square
                self.prev_move_secs = self.premove_fire_secs
                after_pm = board.copy()
                after_pm.push(pm_move)
                follow_fn = getattr(self.engine, "get_follow_on_premove", None)
                if after_pm.outcome() is None and callable(follow_fn):
                    opp_last_spent = (
                        (opp_clocks[-2] - opp_clocks[-1])
                        if len(opp_clocks) >= 2 else 1.0
                    )
                    if opp_last_spent >= 0.18 or self.rng.random() < 0.5:
                        follow_info = {
                            "fens": (fens + [after_pm.fen()])[-8:],
                            "last_moves": (last_moves + [premove])[-7:],
                            "self_clock_times": self_clocks[-8:],
                            "opp_clock_times": opp_clocks[-8:],
                        }
                        self.queued_premove = follow_fn(
                            after_pm,
                            info_dic=follow_info,
                            consecutive_count=self._consecutive_premoves,
                        )
                return MoveDecision(premove, self.premove_fire_secs, "premove")
            # Illegal after the opponent's actual move: Lichess cancels it.
            self._consecutive_premoves = 0

        self._consecutive_premoves = 0

        # Detection + server round-trip apply to every non-premove branch.
        overhead = (self.latency.detection_latency(own_time)
                    + self.latency.network_lag())

        # 2. Ponder-dic fast paths (no engine call at all).
        fast_res = self._try_ponder_fast_paths(board, fens, last_moves, own_time)
        if fast_res is not None:
            fast, is_primary = fast_res
            fast.charged_secs = self._apply_contingent_floor(
                board,
                fens,
                last_moves,
                fast.move_uci,
                own_time,
                fast.charged_secs + overhead,
                is_primary_ponder=is_primary,
                opp_blundered=False,
            )
            self.prev_move_secs = fast.charged_secs
            return fast

        # 3. Full engine path.
        self._ponder_chain_len = 0
        info = {
            "side": self.side,
            "fens": fens[-5:],
            "last_moves": last_moves[-4:],
            "self_clock_times": self_clocks[-8:],
            "opp_clock_times": opp_clocks[-8:],
            "self_initial_time": self.initial_time,
            "opp_initial_time": self.initial_time,
            "self_rating": self.rating,
            "opp_rating": self.opp_rating,
            "prev_move_secs": self.prev_move_secs,
        }
        self.engine.update_info(info)

        if self.engine._decide_resign():
            return MoveDecision(None, overhead + resign_pause(self.rng),
                                "resign")

        out = self.engine.make_move(log=False,
                                    seed=self.rng.randrange(1_000_000))
        move_uci = out["move_made"]
        if chess.Move.from_uci(move_uci) not in board.legal_moves:
            raise RuntimeError(
                f"Engine returned illegal move {move_uci} in {board.fen()}")

        if out.get("ponder_dic"):
            self.ponder_dic.update(out["ponder_dic"])
        self.queued_premove = out.get("premove")

        # Realised think: the client sleeps up to (time_take - MOVE_DELAY),
        # but real compute overruns that floor on heavy positions.
        compute = self.latency.compute_time(phase_of_game(board))
        if out.get("book_fast"):
            # The book fast path skipped the analytics scans and the
            # premove/ponder preparation, so it must not be charged a full
            # move's compute -- that floor is precisely what it exists to
            # duck, and charging it anyway would make the lever look inert.
            compute *= BOOK_FAST_PATH_COMPUTE_FRACTION
        think = max(float(out["time_take"]) - MOVE_DELAY, compute)

        gesture = self._gesture(move_uci, own_time)
        kind = "book" if out.get("book_fast") else "engine"
        total_secs = self._apply_contingent_floor(
            board,
            fens,
            last_moves,
            move_uci,
            own_time,
            overhead + think + gesture,
            is_primary_ponder=False,
            opp_blundered=(getattr(self.engine, "opponent_just_blundered", False) is True),
        )
        self.prev_move_secs = total_secs
        return MoveDecision(move_uci, total_secs, kind)
