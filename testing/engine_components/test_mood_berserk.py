"""Mood should not read a berserked clock as a fresh short time control."""
import types
import unittest

import chess
import chess.engine
import numpy as np

from engine_components.mood_manager import set_mood

FEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"


def _engine(own_time, opp_time, self_initial, opp_initial,
            base_initial=None, eval_cp=50):
    pov = chess.engine.PovScore(chess.engine.Cp(eval_cp), chess.WHITE)
    return types.SimpleNamespace(
        log="",
        input_info={
            "self_initial_time": self_initial,
            "opp_initial_time": opp_initial,
            "base_initial_time": base_initial,
            "self_clock_times": [own_time],
            "opp_clock_times": [opp_time],
            "fens": [FEN],
            "side": chess.WHITE,
        },
        stockfish_analysis=[{"score": pov}],
        lucas_analytics={"complexity": 50, "eff_mob": 50},
        just_blundered=False,
    )


class TestMoodWithBerserkClock(unittest.TestCase):

    def test_normal_fresh_clock_is_still_opening_cocky(self):
        np.random.seed(0)
        engine = _engine(180, 180, self_initial=180, opp_initial=180,
                         base_initial=180)
        self.assertEqual(set_mood(engine), "cocky")

    def test_berserk_fresh_clock_is_not_opening_cocky(self):
        # Live 2026-12-20: bot berserked 3+0 to 90s against a lower-rated
        # opponent; every opening move was logged `cocky` because 89 > 90 -
        # low_time_threshold/2. The underlying time control is 180s and we are
        # a minute behind, so this is not the "blitzing opening moves" case.
        np.random.seed(0)
        engine = _engine(89, 178, self_initial=90, opp_initial=180,
                         base_initial=180)
        self.assertEqual(set_mood(engine), "confident")

    def test_berserk_cocky_time_gap_uses_base_time_control(self):
        # A 20s lead is > 90/6 (old effective window) but < 180/6 (real
        # 3+0 control), so it must not trigger cocky from a 90s clock.
        np.random.seed(0)
        engine = _engine(60, 40, self_initial=90, opp_initial=180,
                         base_initial=180, eval_cp=500)
        self.assertEqual(set_mood(engine), "confident")

    def test_berserk_large_lead_still_cocky(self):
        np.random.seed(0)
        # 35s lead > 180/6, and opponent still above the flagging threshold.
        engine = _engine(80, 45, self_initial=90, opp_initial=180,
                         base_initial=180, eval_cp=500)
        self.assertEqual(set_mood(engine), "cocky")


if __name__ == "__main__":
    unittest.main()
