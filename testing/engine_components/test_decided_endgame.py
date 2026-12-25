"""Guards the simple-decided-endgame eval equalisation.

Real incident (2026-12-25, game 0ba60ae02cc0, move 48...a2): in a simple
winning endgame the myopic tree expanded the forcing a2 liquidation to depth
5 (612.8cp) while the simple Kg4/Kf4 king plan got only a shallow glance
(455.1/508.3cp). Raw evals therefore preferred sacrificing the protected
bishop+pawn pair to a trivial K+P ending, even though the quiet plan kept the
same win and was what the human prior preferred.

The fix does not make root comparisons depth-symmetric: it only flattens the
eval gap among moves that are all still clearly winning when the position is
already a materially simple, decided endgame. Candidates below the winning
floor keep their lower eval so a real drop can still not win the tie-break.
"""
import unittest
from types import SimpleNamespace

import chess

from common.constants import (
    DECIDED_ENDGAME_MIN_EVAL,
    DECIDED_ENDGAME_STILL_WINNING_EVAL,
    WINNING_MATE_CAP,
)
from engine_components import human_search
from engine_components.human_move_logic import (
    compute_human_prior_adjustments,
    equalize_decided_endgame_evals,
)

# Position before 48...a2: Kg5 Bb2 a3 g6 vs Kc2 g2, black to move.
INCIDENT_FEN = "8/8/6p1/6k1/8/p7/1bK3P1/8 b - - 1 47"


def _incident_evals():
    return {
        "a3a2": [612.8, 5],
        "g5f4": [508.3, 1],
        "g5g4": [455.1, 1],
        "g5h4": [418.5, 1],
    }


class TestEqualizeDecidedEndgameEvals(unittest.TestCase):
    def test_incident_position_flattens_winning_moves_and_prior_picks_king_plan(self):
        board = chess.Board(INCIDENT_FEN)
        evals = _incident_evals()
        # Approximate human prior ratios from the logged prior adjustments
        # (Kg4 had p_max / 0 penalty; Kf4 -24cp, a2 -26cp, Kh4 -74cp).
        probs = {"g5g4": 1.0, "g5f4": 0.45, "a3a2": 0.42, "g5h4": 0.085}

        priced = equalize_decided_endgame_evals(board, evals, "endgame")
        for uci in ("a3a2", "g5f4", "g5g4", "g5h4"):
            self.assertEqual(priced[uci][0], 612.8)
        # Depths are metadata, not overwritten.
        self.assertEqual(priced["a3a2"][1], 5)
        self.assertEqual(priced["g5g4"][1], 1)

        adj = compute_human_prior_adjustments(priced, probs, weight=30.0)
        utilities = {u: priced[u][0] + adj.get(u, 0.0) for u in priced}
        self.assertEqual(max(utilities, key=utilities.get), "g5g4")
        self.assertGreater(utilities["g5g4"], utilities["a3a2"])

    def test_inactive_outside_endgame(self):
        board = chess.Board(INCIDENT_FEN)
        evals = _incident_evals()
        self.assertIs(equalize_decided_endgame_evals(board, evals, "midgame"), evals)

    def test_inactive_when_too_many_pieces_remain(self):
        board = chess.Board("4k3/pppppppp/8/8/8/8/PPPPPPPP/4K3 w - - 0 40")
        evals = {"e1e2": [700, 1], "e1d2": [500, 1]}
        self.assertIs(equalize_decided_endgame_evals(board, evals, "endgame"), evals)

    def test_inactive_when_best_eval_not_decided(self):
        board = chess.Board(INCIDENT_FEN)
        evals = {
            "g5g4": [DECIDED_ENDGAME_MIN_EVAL - 50, 1],
            "a3a2": [DECIDED_ENDGAME_MIN_EVAL - 120, 1],
        }
        self.assertIs(equalize_decided_endgame_evals(board, evals, "endgame"), evals)

    def test_still_winning_floor_is_promoted_below_floor_kept(self):
        board = chess.Board(INCIDENT_FEN)
        evals = {
            "g5g4": [620, 1],
            "g5f4": [DECIDED_ENDGAME_STILL_WINNING_EVAL, 1],
            "a3a2": [DECIDED_ENDGAME_STILL_WINNING_EVAL - 1, 1],
        }
        priced = equalize_decided_endgame_evals(board, evals, "endgame")
        self.assertEqual(priced["g5f4"][0], 620)
        self.assertEqual(priced["a3a2"][0], DECIDED_ENDGAME_STILL_WINNING_EVAL - 1)

    def test_compressed_mate_scores_are_not_flattened(self):
        board = chess.Board(INCIDENT_FEN)
        evals = {
            "g5g4": [WINNING_MATE_CAP + 20, 1],
            "a3a2": [612.8, 1],
        }
        self.assertIs(equalize_decided_endgame_evals(board, evals, "endgame"), evals)

    def test_pricing_pipeline_picks_king_move_over_bishop_sacrifice(self):
        board = chess.Board(INCIDENT_FEN)
        engine = SimpleNamespace(
            input_info={
                "self_clock_times": [37], "opp_clock_times": [48],
                "self_initial_time": 180, "base_initial_time": 180,
                "last_moves": [], "position_counts": {},
            },
            stockfish_analysis=None,
            log="",
        )
        probs = {"g5g4": 1.0, "g5f4": 0.45, "a3a2": 0.42, "g5h4": 0.085}
        priced, _liq, liq_bonuses, progress, prior = (
            human_search._apply_downstream_pricing_and_bonuses(
                engine, board, "endgame", _incident_evals(), probs,
                prior_weight=29.9,
            )
        )
        utilities = {
            u: priced[u][0] + liq_bonuses.get(u, 0.0)
            + progress.get(u, 0.0) + prior.get(u, 0.0)
            for u in priced
        }
        self.assertEqual(max(utilities, key=utilities.get), "g5g4")


if __name__ == "__main__":
    unittest.main()
