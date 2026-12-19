"""Unit tests for winning-mate compression (common/utils.py:cap_winning_mate_score).

Pins the invariants that make the cap safe for human-filtered move selection:
- M1 and M2 remain unmistakably extended (never missed).
- M3+ compresses into the ordinary winning centipawn band (~650..770cp),
  allowing practical +650..+900cp wins to compete naturally while staying
  far above equal/slightly-better moves (+100cp).
- Shorter forced mates strictly outrank longer ones (M3 > M4 > ... > M15).
- Opponent mates (m <= 0) and high non-mate cp scores (e.g. +2450cp) are
  completely untouched.
- move_offset=1 keeps root and depth-1 (opponent-to-move) mate scores aligned.
"""
import unittest

import chess.engine

from common.constants import (
    WINNING_MATE_MIN_MOVES, WINNING_MATE_CAP, WINNING_MATE_STEP,
)
from common.utils import extend_mate_score, cap_winning_mate_score


class TestCapWinningMateScore(unittest.TestCase):

    def test_m1_and_m2_stay_fully_extended(self):
        for m in (1, 2):
            score = chess.engine.Mate(m)
            self.assertEqual(
                cap_winning_mate_score(score),
                extend_mate_score(score.score(mate_score=2500)),
            )
            self.assertGreater(cap_winning_mate_score(score), 3500)

    def test_m3_plus_compresses_into_winning_band_and_stays_monotonic(self):
        vals = [cap_winning_mate_score(chess.engine.Mate(m)) for m in range(3, 16)]
        # Strictly decreasing from M3 down to M15
        for earlier, later in zip(vals, vals[1:]):
            self.assertGreater(earlier, later)
        # Bounded cleanly in [cap, cap + 12*step]
        self.assertEqual(vals[-1], WINNING_MATE_CAP)
        self.assertEqual(vals[0], WINNING_MATE_CAP + (15 - WINNING_MATE_MIN_MOVES) * WINNING_MATE_STEP)
        # Still dwarfs equal/slightly-better positions (+100cp)
        self.assertGreater(vals[-1] - 100, 500)
        # M20 clamps at the same floor as M15
        self.assertEqual(
            cap_winning_mate_score(chess.engine.Mate(20)),
            WINNING_MATE_CAP,
        )

    def test_negative_mates_and_non_mate_cp_untouched(self):
        for m in (-1, -2, -3, -10, 0):
            score = chess.engine.Mate(m)
            self.assertEqual(
                cap_winning_mate_score(score),
                extend_mate_score(score.score(mate_score=2500)),
            )
        # High non-mate cp (e.g. up two queens) must NOT be misclassified as Mate(+50)
        for cp in (-1200, 0, 500, 1500, 2450, 2496):
            score = chess.engine.Cp(cp)
            self.assertEqual(
                cap_winning_mate_score(score),
                extend_mate_score(score.score(mate_score=2500)),
            )

    def test_move_offset_aligns_root_and_after_move_ply(self):
        # Root M2 -> after our move opponent sees M1 (mate()==1, offset=1 -> eff_m=2 < 3 -> uncapped)
        self.assertGreater(
            cap_winning_mate_score(chess.engine.Mate(1), move_offset=1),
            3500,
        )
        # Root M3 -> after our move opponent sees M2 (mate()==2, offset=1 -> eff_m=3 -> exact same cap as root M3)
        self.assertEqual(
            cap_winning_mate_score(chess.engine.Mate(2), move_offset=1),
            cap_winning_mate_score(chess.engine.Mate(3), move_offset=0),
        )
        # Root M4 -> after our move opponent sees M3 (mate()==3, offset=1 -> eff_m=4 -> exact same cap as root M4)
        self.assertEqual(
            cap_winning_mate_score(chess.engine.Mate(3), move_offset=1),
            cap_winning_mate_score(chess.engine.Mate(4), move_offset=0),
        )


if __name__ == "__main__":
    unittest.main()
