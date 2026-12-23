"""Guards repetition-aware move pricing.

Why this exists rather than leaning on the parity harness: the harness decides
one move from a fixed position with no game history, so position_counts is
absent there and price_repetitions is a no-op by construction -- a green
harness says nothing about this behaviour either way.

The behaviour being pinned is the fix for the 2026-09-05 loss of a won game.
Black, up two knights for two pawns (+5.2) with 43s of 60s left, shuffled a
knight d6-b5-d6-b5 against a queen shuffling a3-b4-a3 and was auto-drawn by
threefold on chess.com. Both candidates in the (breadth-2) shortlist were the
same knight, and the repeating one led by 3cp, so eval noise picked it; the
engine's own board carries ~7 plies, far short of the 12-ply cycle, so
nothing in the selection path could see the draw coming.

Priced correctly, a threefold is worth a draw whatever the material says --
which cuts both ways, and the losing-side case is pinned here too.
"""
import types
import unittest

import chess

from common.constants import (
    REPETITION_DRAW_EVAL, REPETITION_TWOFOLD_PENALTY, REPETITION_WINNING_EVAL,
    REPETITION_CLOCK_PINNED_PENALTY,
)
from engine_components.human_move_logic import price_repetitions

# The position Black was to move in for the third time, from the logged game.
# Nb5 walks back into a position already seen twice; Nc4 leaves the cycle.
LOOP_FEN = "5r1k/p4pbp/1q1n1np1/8/3P4/Q3P1P1/P4PBP/5RK1 b - - 13 26"
# The position after ...Nb5, which by then had already occurred twice.
REPEATED_EPD = chess.Board(
    "5r1k/p4pbp/1q3np1/1n6/3P4/Q3P1P1/P4PBP/5RK1 w - - 14 27").epd()


def _engine(position_counts, own_time=None, opp_time=None):
    info = {"position_counts": position_counts}
    if own_time is not None:
        info["self_clock_times"] = [own_time]
    if opp_time is not None:
        info["opp_clock_times"] = [opp_time]
    return types.SimpleNamespace(input_info=info, log="")


# Final position of the 2026-12-22 arena draw: after 46...Ke7 white's Qg5+
# made this the third occurrence. Black to move at -60cp, own clock 2.1s
# against the opponent's 16.9s.
CLOCK_PINNED_FEN = "8/5k2/4b3/p7/2p2Qp1/2P3P1/5P1K/r7 b - - 7 46"
# After 46...Ke7, white to move: the position already seen twice.
AFTER_KE7_EPD = chess.Board(
    "8/4k3/4b3/p7/2p2Qp1/2P3P1/5P1K/r7 w - - 8 47").epd()
# After 46...Kg7, white to move: the fresh alternative to Ke7.
AFTER_KG7_EPD = chess.Board(
    "8/6k1/4b3/p7/2p2Qp1/2P3P1/5P1K/r7 w - - 8 47").epd()
# White's Qg5+ after ...Ke7, the third occurrence of the loop position.
QF4_LOOP_EPD = chess.Board(
    "8/4k3/4b3/p5Q1/2p3p1/2P3P1/5P1K/r7 b - - 8 47").epd()

class TestPriceRepetitions(unittest.TestCase):

    def test_threefold_candidate_is_priced_as_a_draw(self):
        """ The exact 2026-09-05 decision: Nb5 led Nc4 by 3cp and was played.
            Priced as the draw it is, Nc4 now wins by the whole margin. """
        board = chess.Board(LOOP_FEN)
        engine = _engine({REPEATED_EPD: 2})
        priced = price_repetitions(engine, board, {"d6b5": [518, 4], "d6c4": [515, 4]})
        self.assertEqual(priced["d6b5"][0], REPETITION_DRAW_EVAL)
        self.assertEqual(priced["d6c4"][0], 515)
        self.assertGreater(priced["d6c4"][0], priced["d6b5"][0])
        # depth_considered must survive, it drives the noise term downstream
        self.assertEqual(priced["d6b5"][1], 4)

    def test_threefold_is_preferred_when_we_are_losing(self):
        """ Signed, not penalised: a perpetual is salvation when lost. """
        board = chess.Board(LOOP_FEN)
        engine = _engine({REPEATED_EPD: 2})
        priced = price_repetitions(engine, board, {"d6b5": [-800, 3], "d6c4": [-750, 3]})
        self.assertEqual(priced["d6b5"][0], REPETITION_DRAW_EVAL)
        self.assertGreater(priced["d6b5"][0], priced["d6c4"][0])

    def test_opponent_immediate_threefold_reply_is_priced_as_draw(self):
        """ Final position of the 2026-12-20 arena loss (won game drawn).

        Black (+14) played ...Kd6, which was only the second occurrence of its
        resulting position, so it just took the twofold penalty. White's
        immediate Rf6+ was the third occurrence of a checked position that had
        already been seen twice, ending the game in a draw.
        """
        board = chess.Board(
            "8/pp4rp/8/3k1R2/2n5/8/P3K3/7q b - - 13 48"
        )
        after_kd6 = chess.Board(
            "8/pp4rp/3k4/5R2/2n5/8/P3K3/7q w - - 14 49"
        ).epd()
        # Position reached by White's Rf6+ after ...Kd6; already seen twice.
        repeated_by_reply = chess.Board(
            "8/pp4rp/3k1R2/8/2n5/8/P3K3/7q b - - 15 49"
        ).epd()
        engine = _engine({after_kd6: 1, repeated_by_reply: 2})
        priced = price_repetitions(
            engine, board, {"d5d6": [1079, 0], "d5d4": [700, 0]}
        )
        self.assertEqual(priced["d5d6"][0], REPETITION_DRAW_EVAL)
        self.assertEqual(priced["d5d4"][0], 700)

    def test_losing_move_allowed_opponent_draw_keeps_its_negative_eval(self):
        """ An opponent drawing reply is only taken by a dominating opponent;
            it must not turn a lost move into a 0 draw. """
        board = chess.Board(
            "8/pp4rp/8/3k1R2/2n5/8/P3K3/7q b - - 13 48"
        )
        repeated_by_reply = chess.Board(
            "8/pp4rp/3k1R2/8/2n5/8/P3K3/7q b - - 15 49"
        ).epd()
        engine = _engine({repeated_by_reply: 2})
        priced = price_repetitions(engine, board, {"d5d6": [-800, 0]})
        self.assertEqual(priced["d5d6"][0], -800)

    def test_twofold_penalised_only_while_winning(self):
        """ The setup move takes a nudge, not a veto, and only when we can
            afford it -- this is what breaks the near-tie that starts a
            shuffle. """
        board = chess.Board(LOOP_FEN)
        engine = _engine({REPEATED_EPD: 1})
        winning = price_repetitions(engine, board, {"d6b5": [518, 4], "d6c4": [515, 4]})
        self.assertEqual(winning["d6b5"][0], 518 - REPETITION_TWOFOLD_PENALTY)
        self.assertGreater(winning["d6c4"][0], winning["d6b5"][0])

        # Not winning enough to spend anything on avoiding it.
        engine = _engine({REPEATED_EPD: 1})
        level = price_repetitions(engine, board, {"d6b5": [REPETITION_WINNING_EVAL, 4]})
        self.assertEqual(level["d6b5"][0], REPETITION_WINNING_EVAL)

    def test_no_counts_is_a_no_op(self):
        """ The simulator and the parity harness supply no counts; they must
            get byte-identical behaviour to before the change. """
        board = chess.Board(LOOP_FEN)
        original = {"d6b5": [518, 4], "d6c4": [515, 4]}
        for counts in (None, {}):
            priced = price_repetitions(_engine(counts), board, original)
            self.assertEqual(priced, original)

    def test_unrelated_positions_untouched(self):
        board = chess.Board(LOOP_FEN)
        engine = _engine({REPEATED_EPD: 2})
        priced = price_repetitions(engine, board, {"d6c4": [515, 4], "f6g4": [400, 2]})
        self.assertEqual(priced, {"d6c4": [515, 4], "f6g4": [400, 2]})

    def test_clock_pinned_repeat_is_penalised_in_near_equal_position(self):
        """ 2026-12-22: Black (to move) was -60cp with 2.1s against 16.9s.
            46...Ke7 is the second occurrence (seen == 1) and used to be left
            alone because the twofold penalty needs a winning eval; while
            pinned it should now lose to the fresh Kg7. """
        board = chess.Board(CLOCK_PINNED_FEN)
        counts = {AFTER_KE7_EPD: 1}
        engine = _engine(counts, own_time=2.1, opp_time=16.9)
        priced = price_repetitions(
            engine, board, {"f7e7": [-60, 1], "f7g7": [-100, 0]})
        self.assertEqual(priced["f7e7"][0], -60 - REPETITION_CLOCK_PINNED_PENALTY)
        self.assertEqual(priced["f7g7"][0], -100)
        self.assertGreater(priced["f7g7"][0], priced["f7e7"][0])

    def test_clock_pinned_allowing_opponent_threefold_is_penalised(self):
        """ From a losing eval, handing the opponent the third occurrence is
            a loss of the flag race, not neutral. """
        board = chess.Board(CLOCK_PINNED_FEN)
        # ...Ke7 leaves White's Qg5+ on a position already seen twice.
        counts = {AFTER_KE7_EPD: 1, QF4_LOOP_EPD: 2}
        engine = _engine(counts, own_time=2.1, opp_time=16.9)
        priced = price_repetitions(
            engine, board, {"f7e7": [-60, 1], "f7g7": [-100, 0]})
        self.assertEqual(priced["f7e7"][0], -60 - REPETITION_CLOCK_PINNED_PENALTY)
        self.assertGreater(priced["f7g7"][0], priced["f7e7"][0])

    def test_clock_advantage_leaves_repeat_alone(self):
        """ The same twofold with plenty of time on both sides (opponent not
            low enough to flag) is the old behaviour. """
        board = chess.Board(CLOCK_PINNED_FEN)
        engine = _engine({AFTER_KE7_EPD: 1}, own_time=60.0, opp_time=40.0)
        priced = price_repetitions(engine, board, {"f7e7": [-60, 1]})
        self.assertEqual(priced["f7e7"][0], -60)

    def test_clock_advantage_with_opponent_low_penalises_repeat(self):
        """ We are ahead on the clock and the opponent is low (<=
            REPETITION_FLAG_OPP_TIME): now the repeat is the draw they cannot
            otherwise get, so it is penalised rather than left alone. """
        board = chess.Board(CLOCK_PINNED_FEN)
        engine = _engine({AFTER_KE7_EPD: 1}, own_time=20.0, opp_time=5.0)
        priced = price_repetitions(engine, board, {"f7e7": [-60, 1]})
        self.assertEqual(priced["f7e7"][0], -60 - REPETITION_CLOCK_PINNED_PENALTY)

    def test_clock_pinned_clearly_lost_keeps_its_draw(self):
        """ From a clearly lost position a repeat is still worth having:
            a first repeat (not yet a threefold) is untouched, and a move
            that completes a threefold is priced as the signed draw (0), not
            penalised -- the losing side may still take the draw. """
        board = chess.Board(CLOCK_PINNED_FEN)
        engine = _engine({AFTER_KE7_EPD: 1}, own_time=2.1, opp_time=16.9)
        priced = price_repetitions(engine, board, {"f7e7": [-600, 1]})
        self.assertEqual(priced["f7e7"][0], -600)

        # A move that completes the threefold is still priced as the signed
        # draw (0) even when pinned: the losing side keeps its draw.
        board_after = chess.Board(AFTER_KE7_EPD)
        board_after.push_uci("f4g5")
        self.assertEqual(board_after.epd(), QF4_LOOP_EPD)
        after_kf7 = chess.Board(board_after.fen())
        after_kf7.push_uci("e7f7")
        engine = _engine({QF4_LOOP_EPD: 2, after_kf7.epd(): 2},
                         own_time=2.1, opp_time=16.9)
        priced = price_repetitions(
            engine, board_after, {"e7f7": [-600, 0]})
        self.assertEqual(priced["e7f7"][0], REPETITION_DRAW_EVAL)

    def test_flagging_threefold_is_penalised(self):
        """ 2026-12-22 Game 6 (lichess JHFePrK8): 44s vs 21s, White to move,
            equal eval. Qf5+ completes a threefold; flagging beats taking the
            draw, so it is priced as a loss, not 0. """
        board = chess.Board(
            "8/2q3pk/4Qp1p/p3p3/1p2P3/1P4P1/1P3PKP/8 w - - 16 40")
        after_qf5 = chess.Board(
            "8/2q3pk/5p1p/p3pQ2/1p2P3/1P4P1/1P3PKP/8 b - - 17 40").epd()
        counts = {after_qf5: 2}
        engine = _engine(counts, own_time=44.0, opp_time=21.0)
        priced = price_repetitions(
            engine, board, {"e6f5": [0, 3], "e6d5": [-115, 2], "h4": [-21, 2]})
        self.assertEqual(priced["e6f5"][0], -REPETITION_CLOCK_PINNED_PENALTY)
        self.assertGreater(priced["h4"][0], priced["e6f5"][0])

    def test_flagging_first_repeat_is_penalised(self):
        """ The setup move: a first repeat while flagging takes the penalty,
            so the shuffle never starts. """
        board = chess.Board(
            "8/2q3pk/4Qp1p/p3p3/1p2P3/1P4P1/1P3PKP/8 w - - 16 40")
        after_qf5 = chess.Board(
            "8/2q3pk/5p1p/p3pQ2/1p2P3/1P4P1/1P3PKP/8 b - - 17 40").epd()
        engine = _engine({after_qf5: 1}, own_time=44.0, opp_time=21.0)
        priced = price_repetitions(engine, board, {"e6f5": [0, 3]})
        self.assertEqual(priced["e6f5"][0], -REPETITION_CLOCK_PINNED_PENALTY)

    def test_flagging_clearly_lost_keeps_its_draw(self):
        """ A clearly lost position still takes the draw: flagging is a plan
            while there is a game to win, not a reason to throw a lost one. """
        board = chess.Board(
            "8/2q3pk/4Qp1p/p3p3/1p2P3/1P4P1/1P3PKP/8 w - - 16 40")
        after_qf5 = chess.Board(
            "8/2q3pk/5p1p/p3pQ2/1p2P3/1P4P1/1P3PKP/8 b - - 17 40").epd()
        engine = _engine({after_qf5: 2}, own_time=44.0, opp_time=21.0)
        priced = price_repetitions(engine, board, {"e6f5": [-600, 3]})
        self.assertEqual(priced["e6f5"][0], REPETITION_DRAW_EVAL)

    def test_not_flagging_when_clock_even(self):
        """ 44s vs 21s is flagging; equal clocks or an opponent above the low
            time limit are not. """
        board = chess.Board(
            "8/2q3pk/4Qp1p/p3p3/1p2P3/1P4P1/1P3PKP/8 w - - 16 40")
        after_qf5 = chess.Board(
            "8/2q3pk/5p1p/p3pQ2/1p2P3/1P4P1/1P3PKP/8 b - - 17 40").epd()
        # Even clocks: no edge.
        engine = _engine({after_qf5: 2}, own_time=21.0, opp_time=21.0)
        priced = price_repetitions(engine, board, {"e6f5": [0, 3]})
        self.assertEqual(priced["e6f5"][0], REPETITION_DRAW_EVAL)
        # Opponent has time to spare even though we are ahead.
        engine = _engine({after_qf5: 2}, own_time=44.0, opp_time=31.0)
        priced = price_repetitions(engine, board, {"e6f5": [0, 3]})
        self.assertEqual(priced["e6f5"][0], REPETITION_DRAW_EVAL)
        # We are behind on the clock (opponent is the one with time).
        engine = _engine({after_qf5: 2}, own_time=21.0, opp_time=25.0)
        priced = price_repetitions(engine, board, {"e6f5": [0, 3]})
        self.assertEqual(priced["e6f5"][0], REPETITION_DRAW_EVAL)

    def test_flagging_only_needs_a_small_clock_edge(self):
        """ A small lead is enough: 24s vs 21s is flagging, not 2x. """
        board = chess.Board(
            "8/2q3pk/4Qp1p/p3p3/1p2P3/1P4P1/1P3PKP/8 w - - 16 40")
        after_qf5 = chess.Board(
            "8/2q3pk/5p1p/p3pQ2/1p2P3/1P4P1/1P3PKP/8 b - - 17 40").epd()
        engine = _engine({after_qf5: 2}, own_time=24.0, opp_time=21.0)
        priced = price_repetitions(engine, board, {"e6f5": [0, 3]})
        self.assertEqual(priced["e6f5"][0], -REPETITION_CLOCK_PINNED_PENALTY)

    def test_none_evals_survive(self):
        """ re_evaluate returns [None, 0] for candidates it ran out of time
            for; pricing must pass them through untouched. """
        board = chess.Board(LOOP_FEN)
        engine = _engine({REPEATED_EPD: 2})
        priced = price_repetitions(engine, board, {"d6b5": [None, 0]})
        self.assertEqual(priced["d6b5"], [None, 0])


if __name__ == "__main__":
    unittest.main()
