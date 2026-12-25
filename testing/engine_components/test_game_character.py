"""Guards per-game character coupling and marginal preservation.

sample_game_character draws the latent multipliers that create between-game
variance. Several draws share one snappiness latent z_snap so premove
eagerness, ponder coverage and ponder-snap align on one axis instead of
cancelling in the realised per-game instant_move_rate. game_snap_gate stays
independent so slow games do not pile long thinks onto sharp positions.

These tests pin both sides of the design:
  1. The snappy fast-path channels (premove_sf, ponder_width up;
     ponder_snap_sf down) align on one snappiness axis across games.
  2. game_snap_gate stays uniform on its configured range and independent of
     the snappiness draws.
  3. The removed per-game pace draw is not reintroduced.
"""
import types
import unittest

import numpy as np

from common.constants import GAME_PONDER_WIDTH_BASE, GAME_SNAP_GATE_RANGE
from engine_components.game_character import sample_game_character


def _stub_engine():
    return types.SimpleNamespace(
        log="",
        game_ponder_width_base=GAME_PONDER_WIDTH_BASE,
        game_premove_sf=None,
        game_ponder_snap_sf=None,
        game_scramble_fire_sf=None,
        game_snap_gate=None,
        game_scramble_skill=None,
        game_ponder_width=None,
    )


class TestGameCharacterCoupling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        np.random.seed(424242)
        n = 4000
        cls.premove = np.empty(n)
        cls.ponder_snap = np.empty(n)
        cls.snap_gate = np.empty(n)
        cls.ponder_width = np.empty(n)
        eng = _stub_engine()
        for i in range(n):
            sample_game_character(eng)
            cls.premove[i] = eng.game_premove_sf
            cls.ponder_snap[i] = eng.game_ponder_snap_sf
            cls.snap_gate[i] = eng.game_snap_gate
            cls.ponder_width[i] = eng.game_ponder_width

    def test_snappy_fast_paths_align_on_one_axis(self):
        # Larger premove_sf / ponder_width = more sub-1s fast-path moves;
        # smaller ponder_snap_sf = shorter ponder response waits.
        self.assertGreater(np.corrcoef(self.premove, self.ponder_width)[0, 1], 0.45)
        self.assertLess(np.corrcoef(self.premove, self.ponder_snap)[0, 1], -0.45)
        self.assertAlmostEqual(float(np.corrcoef(self.snap_gate, self.premove)[0, 1]),
                               0.0, delta=0.06)

    def test_no_per_game_pace_draw(self):
        eng = _stub_engine()
        sample_game_character(eng)
        self.assertFalse(hasattr(eng, "game_pace_sf"))

    def test_snap_gate_marginal_is_uniform_on_configured_range(self):
        lo, hi = GAME_SNAP_GATE_RANGE
        self.assertTrue(np.all((self.snap_gate >= lo) & (self.snap_gate <= hi)))
        expected_mean = 0.5 * (lo + hi)
        expected_std = (hi - lo) / np.sqrt(12.0)
        self.assertAlmostEqual(float(np.mean(self.snap_gate)), expected_mean, delta=0.01)
        self.assertAlmostEqual(float(np.std(self.snap_gate)), expected_std, delta=0.01)


if __name__ == "__main__":
    unittest.main()
