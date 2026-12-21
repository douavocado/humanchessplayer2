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
    WINNING_CP_SOFT_START,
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

    def test_negative_mates_and_normal_cp_untouched(self):
        for m in (-1, -2, -3, -10, 0):
            score = chess.engine.Mate(m)
            self.assertEqual(
                cap_winning_mate_score(score),
                extend_mate_score(score.score(mate_score=2500)),
            )
        # Normal non-mate cp (<= WINNING_CP_SOFT_START) is completely untouched.
        for cp in (-1200, -100, 0, 250, 500, WINNING_CP_SOFT_START):
            score = chess.engine.Cp(cp)
            self.assertEqual(cap_winning_mate_score(score), cp)

    def test_large_non_mate_cp_stays_below_m3_plus_and_never_explodes(self):
        # Non-mate winning cp above WINNING_CP_SOFT_START compresses
        # monotonically into [WINNING_CP_SOFT_START, WINNING_MATE_CAP - 1],
        # so a +1000cp shuffle never outranks a forced M3..M15, and huge
        # pawn-endgame cp scores (+5560) never explode via extend_mate_score.
        cps = [600, 700, 800, 1000, 1500, 2450, 2496, 5560, 50000]
        vals = [cap_winning_mate_score(chess.engine.Cp(cp)) for cp in cps]
        for earlier, later in zip(vals, vals[1:]):
            self.assertLessEqual(earlier, later)
        self.assertLess(vals[-1], WINNING_MATE_CAP)
        self.assertLess(vals[-1], cap_winning_mate_score(chess.engine.Mate(15)))
        # extend_mate_score itself must not amplify non-mate scores > mate_score
        self.assertEqual(extend_mate_score(5560), 5560)
        self.assertGreater(extend_mate_score(2499), 3500)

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
