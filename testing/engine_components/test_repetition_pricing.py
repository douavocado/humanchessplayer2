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
)
from engine_components.human_move_logic import price_repetitions

# The position Black was to move in for the third time, from the logged game.
# Nb5 walks back into a position already seen twice; Nc4 leaves the cycle.
LOOP_FEN = "5r1k/p4pbp/1q1n1np1/8/3P4/Q3P1P1/P4PBP/5RK1 b - - 13 26"
# The position after ...Nb5, which by then had already occurred twice.
REPEATED_EPD = chess.Board(
    "5r1k/p4pbp/1q3np1/1n6/3P4/Q3P1P1/P4PBP/5RK1 w - - 14 27").epd()


def _engine(position_counts):
    return types.SimpleNamespace(
        input_info={"position_counts": position_counts},
        log="",
    )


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

    def test_none_evals_survive(self):
        """ re_evaluate returns [None, 0] for candidates it ran out of time
            for; pricing must pass them through untouched. """
        board = chess.Board(LOOP_FEN)
        engine = _engine({REPEATED_EPD: 2})
        priced = price_repetitions(engine, board, {"d6b5": [None, 0]})
        self.assertEqual(priced["d6b5"], [None, 0])


if __name__ == "__main__":
    unittest.main()
