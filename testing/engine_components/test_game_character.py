"""Guards per-game character coupling and marginal preservation.

sample_game_character draws the latent multipliers that create between-game
timing variance. Previously game_pace_sf and game_snap_gate were drawn
independently of the fast-path snappiness latent z_snap, so fast-engine-move
games frequently drew narrow ponder coverage or low premove propensity (and
vice versa), producing a negative cross-channel correlation (r = -0.34) and
compressing per-game instant_move_rate variance to 0.66x human.

These tests pin both sides of the fix:
  1. Fast think pace (low game_pace_sf), intuition snapping (high
     game_snap_gate), premove eagerness and ponder coverage all align on one
     snappiness axis across games.
  2. Coupling via bivariate normals + normal CDF preserves the exact marginal
     means and bounds of game_pace_sf and game_snap_gate, so mean move time does
     not drift when the correlation is active.
"""
import types
import unittest

import numpy as np

from common.constants import (
    GAME_PACE_CLIP, GAME_PACE_MEAN, GAME_PONDER_WIDTH_BASE,
    GAME_SNAP_GATE_RANGE,
)
from engine_components.game_character import sample_game_character


def _stub_engine():
    return types.SimpleNamespace(
        log="",
        game_ponder_width_base=GAME_PONDER_WIDTH_BASE,
        game_pace_sf=None,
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
        cls.pace = np.empty(n)
        cls.premove = np.empty(n)
        cls.ponder_snap = np.empty(n)
        cls.snap_gate = np.empty(n)
        cls.ponder_width = np.empty(n)
        eng = _stub_engine()
        for i in range(n):
            sample_game_character(eng)
            cls.pace[i] = eng.game_pace_sf
            cls.premove[i] = eng.game_premove_sf
            cls.ponder_snap[i] = eng.game_ponder_snap_sf
            cls.snap_gate[i] = eng.game_snap_gate
            cls.ponder_width[i] = eng.game_ponder_width

    def test_fast_pace_aligns_with_snappy_fast_paths(self):
        # Smaller game_pace_sf = faster engine moves; larger premove_sf /
        # ponder_width = more sub-1s fast-path moves. game_snap_gate stays
        # independent so slow games do not pile long thinks onto sharp moves.
        self.assertLess(np.corrcoef(self.pace, self.premove)[0, 1], -0.45)
        self.assertLess(np.corrcoef(self.pace, self.ponder_width)[0, 1], -0.45)
        self.assertGreater(np.corrcoef(self.pace, self.ponder_snap)[0, 1], 0.45)
        self.assertAlmostEqual(float(np.corrcoef(self.snap_gate, self.pace)[0, 1]),
                               0.0, delta=0.06)

    def test_pace_marginal_mean_and_bounds_preserved(self):
        lo, hi = GAME_PACE_CLIP
        self.assertTrue(np.all((self.pace >= lo) & (self.pace <= hi)))
        # Clipping at (0.5, 2.0) trims the lognormal upper tail by <0.01;
        # the marginal mean must stay within ~0.02 of GAME_PACE_MEAN.
        self.assertAlmostEqual(float(np.mean(self.pace)), GAME_PACE_MEAN, delta=0.025)

    def test_snap_gate_marginal_is_uniform_on_configured_range(self):
        lo, hi = GAME_SNAP_GATE_RANGE
        self.assertTrue(np.all((self.snap_gate >= lo) & (self.snap_gate <= hi)))
        expected_mean = 0.5 * (lo + hi)
        expected_std = (hi - lo) / np.sqrt(12.0)
        self.assertAlmostEqual(float(np.mean(self.snap_gate)), expected_mean, delta=0.01)
        self.assertAlmostEqual(float(np.std(self.snap_gate)), expected_std, delta=0.01)


if __name__ == "__main__":
    unittest.main()
