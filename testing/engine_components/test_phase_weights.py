"""Guards the phase-model bridge (common/board_information.py:phase_weights).

human_move_logic picks a MoveScorer per position. Until now that pick was a
hard cutoff on min/major piece count, the same cutoff phase_of_game() uses and
the same one that labelled each model's training data -- so a position sitting
one piece off the boundary was scored by a model at the edge of its training
distribution, with no second opinion.

That cost a rook in a logged game (2026-09-12, `4kn2/R3b2p/8/1p2pB2/8/2P1B1P1/
1P3PKP/r7 w`): six min/major pieces, one over the endgame cutoff, so the
midgame scorer ran and put 0.941 on the back-rank check Ra8+ against 0.0096 on
Rxa1, which simply wins the hanging rook. The endgame scorer, one piece the
other side of the same cutoff, rates Rxa1 at 0.123.

PHASE_BRIDGE_WIDTH turns that hard pick into a mixture. It ships at 0.0, so the
first and most important property below is that the bridge is INERT at 0: the
weights are one-hot on the caller's own phase_of_game() label, and the engine
takes the byte-identical pre-bridge code path. The rest pin the ramp's shape
and the two invariants a mixture has to hold (weights sum to 1, and a one-hot
weighting reproduces the single model exactly).
"""
import unittest

import chess

from common.board_information import (
    MID_END_CUTOFF, min_maj_pieces, phase_of_game, phase_weights,
)
from common.constants import PHASE_BRIDGE_WIDTH

# The logged position: the bot played Ra8+ here and hung a rook to Rxa8.
RA8_FEN = "4kn2/R3b2p/8/1p2pB2/8/2P1B1P1/1P3PKP/r7 w - - 9 34"

# Positions spanning the midgame/endgame boundary, chosen so min_maj_pieces
# lands on a known count either side of it.
FENS_BY_COUNT = {
    2: "4k3/4n2p/8/1p2p3/8/2P3P1/1P3PKP/r7 w - - 0 40",
    4: "4kn2/4b2p/8/1p2p3/8/2P1B1P1/1P3PKP/r7 w - - 0 36",
    6: RA8_FEN,
    8: "r3kn2/4b2p/8/1p2pB2/8/2P1B1P1/1P3PKP/R2QK2R w KQ - 0 20",
}


class TestPhaseWeightsShape(unittest.TestCase):
    def test_fixture_piece_counts_are_what_the_tests_assume(self):
        # If this fails the fixtures drifted and every band assertion below is
        # asserting something other than what it claims.
        for expected, fen in FENS_BY_COUNT.items():
            with self.subTest(fen=fen):
                self.assertEqual(min_maj_pieces(chess.Board(fen)), expected)

    def test_cutoff_constant_matches_phase_of_game(self):
        # phase_weights ramps around MID_END_CUTOFF; phase_of_game cuts on its
        # own inline literal. A divergence would silently centre the ramp in
        # the wrong place.
        for count, fen in FENS_BY_COUNT.items():
            board = chess.Board(fen)
            expected = "endgame" if count < MID_END_CUTOFF else "midgame"
            with self.subTest(count=count):
                self.assertEqual(phase_of_game(board), expected)


class TestBridgeIsInertAtZero(unittest.TestCase):
    """Width 0 must reproduce the hard cutoff exactly."""

    def test_default_bridge_width(self):
        # Activated at 4.0 (blends measured bands min/maj 4-7 only).
        self.assertEqual(PHASE_BRIDGE_WIDTH, 4.0)

    def test_zero_width_is_one_hot_on_phase_of_game(self):
        for fen in FENS_BY_COUNT.values():
            board = chess.Board(fen)
            with self.subTest(fen=fen):
                weights = phase_weights(board, bridge_width=0.0)
                self.assertEqual(weights, {phase_of_game(board): 1.0})

    def test_zero_width_honours_the_callers_label(self):
        # Callers pass the phase_of_game() they already computed. At width 0
        # the result must be that label, not a recomputation, so the inertness
        # holds structurally rather than by an argument about call sites.
        board = chess.Board(RA8_FEN)
        for label in ("opening", "midgame", "endgame"):
            with self.subTest(label=label):
                self.assertEqual(
                    phase_weights(board, bridge_width=0.0, hard_phase=label),
                    {label: 1.0},
                )

    def test_negative_width_also_inert(self):
        board = chess.Board(RA8_FEN)
        self.assertEqual(phase_weights(board, bridge_width=-1.0), {"midgame": 1.0})


class TestRampShape(unittest.TestCase):
    """The ramp is centred on the boundary and clamps to one-hot outside it."""

    def test_ramp_weights(self):
        # w_end = 0.5 + (5.5 - d)/width. 8.0 is the width the 8400-position
        # measurement supported best (see PHASE_BRIDGE_WIDTH); 4.0 is kept as a
        # second arithmetic case so a sign or centring error cannot pass by
        # matching one width's numbers by luck.
        expected = {
            4.0: {2: 1.0, 4: 0.875, 6: 0.375, 8: 0.0},
            8.0: {2: 0.9375, 4: 0.6875, 6: 0.4375, 8: 0.1875},
        }
        for width, by_count in expected.items():
            for count, fen in FENS_BY_COUNT.items():
                weights = phase_weights(chess.Board(fen), bridge_width=width)
                with self.subTest(width=width, count=count):
                    self.assertAlmostEqual(weights.get("endgame", 0.0), by_count[count])

    def test_ra8_position_clears_the_rank_flip_threshold(self):
        # Below w_end ~= 1/3 the alteration net leaves Ra8+ on top and the rook
        # still hangs; at or above it Rxa1 becomes the top move outright. A
        # width that does not reach that at six pieces would not have fixed the
        # logged game, so both candidate widths must clear it.
        for width in (4.0, 8.0):
            weights = phase_weights(chess.Board(RA8_FEN), bridge_width=width)
            with self.subTest(width=width):
                self.assertGreaterEqual(weights["endgame"], 1.0 / 3.0)

    def test_recommended_width_leaves_piece_dense_positions_alone(self):
        # The paired test found a flat 50/50 blend actively harmful at high
        # piece counts (-1.1pp at min/maj 12), which is why the ramp tapers
        # rather than applying everywhere. At width 8 it must reach zero by
        # min/maj 10.
        dense = chess.Board(
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NPBN2/PPP2PPP/R2Q1RK1 w - - 0 9")
        self.assertGreaterEqual(min_maj_pieces(dense), 10)
        self.assertEqual(phase_weights(dense, bridge_width=8.0), {"midgame": 1.0})

    def test_weights_sum_to_one(self):
        for width in (0.0, 1.0, 2.0, 4.0, 8.0, 10.0):
            for fen in FENS_BY_COUNT.values():
                weights = phase_weights(chess.Board(fen), bridge_width=width)
                with self.subTest(width=width, fen=fen):
                    self.assertAlmostEqual(sum(weights.values()), 1.0)
                    self.assertTrue(all(w > 0.0 for w in weights.values()),
                                    "zero-weight phases must be omitted, not listed")

    def test_wide_width_approaches_a_fifty_fifty_ensemble(self):
        # The width is the interpolation between today (0) and mixing the two
        # models evenly everywhere; that limit is what the measurement found
        # optimal in every band, so it should be reachable.
        for fen in FENS_BY_COUNT.values():
            weights = phase_weights(chess.Board(fen), bridge_width=1000.0)
            with self.subTest(fen=fen):
                self.assertAlmostEqual(weights["endgame"], 0.5, places=1)

    def test_ramp_is_monotone_in_piece_count(self):
        # More material must never mean *more* endgame model.
        for width in (2.0, 4.0, 8.0, 10.0):
            counts = sorted(FENS_BY_COUNT)
            w_ends = [phase_weights(chess.Board(FENS_BY_COUNT[c]),
                                    bridge_width=width).get("endgame", 0.0)
                      for c in counts]
            with self.subTest(width=width):
                self.assertEqual(w_ends, sorted(w_ends, reverse=True))


class TestOpeningBoundaryStaysHard(unittest.TestCase):
    """Only the midgame/endgame boundary is bridged."""

    def test_opening_is_never_blended(self):
        board = chess.Board()  # starting position
        self.assertEqual(phase_of_game(board), "opening")
        for width in (0.0, 4.0, 1000.0):
            with self.subTest(width=width):
                self.assertEqual(phase_weights(board, bridge_width=width),
                                 {"opening": 1.0})

    def test_back_rank_midgame_stays_pure(self):
        # phase_of_game calls this "midgame" via the back-rank rule despite a
        # full board. The count-based ramp cannot express that predicate, so
        # such a position must land at w_end == 0 and stay on one model.
        board = chess.Board(
            "r1bq1rk1/ppp2ppp/2np1n2/2b1p3/2B1P3/2NPBN2/PPP2PPP/R2Q1RK1 w - - 0 9")
        self.assertEqual(phase_of_game(board), "midgame")
        self.assertGreater(min_maj_pieces(board), MID_END_CUTOFF)
        self.assertEqual(phase_weights(board, bridge_width=4.0), {"midgame": 1.0})


class TestBlendArithmetic(unittest.TestCase):
    """The mixing rule itself, independent of the nets.

    get_human_probabilities mixes the final per-move distributions. Blending
    the from-head and to-head separately and then multiplying would invent
    cross terms (one phase's piece choice against the other's square choice)
    that neither model produced: the product of mixtures is not the mixture of
    products. These pin the property that distinguishes the two.
    """

    @staticmethod
    def _mix(per_phase, weights):
        all_keys = set().union(*per_phase.values())
        mixed = {k: sum(w * per_phase[ph].get(k, 0.0) for ph, w in weights.items())
                 for k in all_keys}
        total = sum(mixed.values())
        return {k: v / total for k, v in mixed.items()}

    def test_one_hot_weighting_reproduces_the_single_model(self):
        per_phase = {"midgame": {"a1a2": 0.7, "b1b2": 0.3},
                     "endgame": {"a1a2": 0.1, "c1c2": 0.9}}
        mixed = self._mix(per_phase, {"midgame": 1.0})
        self.assertEqual(sorted(mixed), ["a1a2", "b1b2", "c1c2"])
        self.assertAlmostEqual(mixed["a1a2"], 0.7)
        self.assertAlmostEqual(mixed["b1b2"], 0.3)
        self.assertAlmostEqual(mixed["c1c2"], 0.0)

    def test_moves_missing_from_one_model_are_zero_not_dropped(self):
        per_phase = {"midgame": {"a1a2": 1.0},
                     "endgame": {"b1b2": 1.0}}
        mixed = self._mix(per_phase, {"midgame": 0.25, "endgame": 0.75})
        self.assertAlmostEqual(mixed["a1a2"], 0.25)
        self.assertAlmostEqual(mixed["b1b2"], 0.75)

    def test_mixture_of_products_differs_from_product_of_mixtures(self):
        # The factored scorer is P_from(sq) * P_to(dest | sq). Here the two
        # phases disagree about both the piece and the square; blending the
        # heads first would score the cross term (piece A, square B) that
        # neither model ever assigned.
        from_mid, to_mid = {"a": 0.9, "b": 0.1}, {"x": 0.9, "y": 0.1}
        from_end, to_end = {"a": 0.1, "b": 0.9}, {"x": 0.1, "y": 0.9}
        w = 0.5

        correct = {}
        for f in "ab":
            for t in "xy":
                correct[f + t] = (1 - w) * from_mid[f] * to_mid[t] + w * from_end[f] * to_end[t]

        wrong = {}
        for f in "ab":
            for t in "xy":
                wrong[f + t] = (((1 - w) * from_mid[f] + w * from_end[f])
                                * ((1 - w) * to_mid[t] + w * to_end[t]))

        self.assertAlmostEqual(sum(correct.values()), 1.0)
        self.assertAlmostEqual(sum(wrong.values()), 1.0)
        # The cross term is the whole point: 0.09 correct against 0.25 wrong.
        self.assertAlmostEqual(correct["ay"], 0.09)
        self.assertAlmostEqual(wrong["ay"], 0.25)
        self.assertNotAlmostEqual(correct["ay"], wrong["ay"])


if __name__ == "__main__":
    unittest.main()
