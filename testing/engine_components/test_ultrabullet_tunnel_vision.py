"""Tests for UltraBullet directional tunnel vision and stronger mouse-distance pricing."""
from __future__ import annotations

import types
import unittest

import chess

from common.constants import SCRAMBLE_TUNNEL_TARGET_CAPTURE_CP
from engine_components import human_search, tunnel_vision
from engine_components.human_move_logic import human_scramble_mouse_adjustments


def _engine(base_initial_time=15, own_time=14):
    return types.SimpleNamespace(
        log="",
        input_info={
            "side": chess.WHITE,
            "base_initial_time": base_initial_time,
            "self_initial_time": base_initial_time,
            "opp_initial_time": base_initial_time,
            "self_clock_times": [own_time],
            "opp_clock_times": [own_time],
            "last_moves": [],
            "fens": [],
            "position_counts": {},
        },
        stockfish_analysis=None,
    )


class TestStrongerMouseDistancePricing(unittest.TestCase):
    def test_far_piece_is_penalised_much_more_than_near_continuation(self):
        board = chess.Board("6k1/8/8/8/3R4/8/8/7K w - - 2 40")
        evals = {"d4d7": [50, 1], "h1g2": [50, 1]}
        adj = human_scramble_mouse_adjustments(
            board, evals, 10.0, {"last_moves": ["d1d4", "g7g8"]}
        )
        # Previously ~80-100cp at this clock; now >=140cp.
        self.assertGreater(adj["d4d7"] - adj["h1g2"], 140.0)

    def test_long_move_span_is_penalised_more_than_short_span(self):
        board = chess.Board("6k1/8/8/8/3R4/8/8/7K w - - 2 40")
        evals = {"d4d7": [50, 1], "d4d5": [50, 1]}
        adj = human_scramble_mouse_adjustments(
            board, evals, 10.0, {"last_moves": ["d1d4", "g7g8"]}
        )
        self.assertLess(adj["d4d7"], adj["d4d5"] - 20.0)


class TestTunnelFocus(unittest.TestCase):
    def test_focus_active_under_time_pressure_regardless_of_control_label(self):
        board = chess.Board("4k3/8/8/3n4/2P5/8/8/4K3 w - - 0 1")
        probs = {"c4d5": 0.6, "e1f2": 0.4}
        relaxed_eng = _engine(base_initial_time=60, own_time=55)
        self.assertIsNone(tunnel_vision.prepare_focus(relaxed_eng, board, probs))
        self.assertIsNone(relaxed_eng.tunnel_focus)
        # Late scramble in a 60+0 game: same low clock engages the tunnel.
        bullet_scramble_eng = _engine(base_initial_time=60, own_time=14)
        focus_bullet = tunnel_vision.prepare_focus(bullet_scramble_eng, board, probs)
        self.assertIsNotNone(focus_bullet)
        self.assertEqual(focus_bullet["kind"], "hunt")
        self.assertEqual(focus_bullet["target_sq"], chess.D5)
        ultra_eng = _engine(base_initial_time=15, own_time=14)
        focus = tunnel_vision.prepare_focus(ultra_eng, board, probs)
        self.assertIsNotNone(focus)
        self.assertEqual(focus["kind"], "hunt")

    def test_focus_follows_moved_piece_and_expires(self):
        # White's focused knight started on g1 and moved to f3; ply is 2 now.
        board = chess.Board(
            "rnbqkb1r/pppppppp/5n2/8/8/5N2/PPPPPPPP/RNBQKB1R w KQkq - 2 2"
        )
        focus = {
            "kind": "piece",
            "piece_sq": chess.G1,
            "target_sq": None,
            "created_ply": 0,
            "expires_ply": 10,
        }
        info = {"last_moves": ["g1f3", "g8f6"]}
        followed = tunnel_vision._follow_and_validate(board, focus, info)
        self.assertIsNotNone(followed)
        self.assertEqual(followed["piece_sq"], chess.F3)
        expired = dict(focus, expires_ply=2)
        self.assertIsNone(tunnel_vision._follow_and_validate(board, expired, info))

    def test_hunt_focus_boosts_target_capture_and_suppresses_unrelated_move(self):
        board = chess.Board("4k3/8/8/3n4/2P5/8/8/4K3 w - - 0 1")
        focus = {
            "kind": "hunt",
            "piece_sq": chess.C4,
            "target_sq": chess.D5,
            "created_ply": 0,
            "expires_ply": 10,
        }
        eng = _engine()
        eng.tunnel_focus = focus
        adj = tunnel_vision.adjustments(
            eng, board, {"c4d5": [0, 1], "e1f2": [0, 1]}, focus=focus
        )
        self.assertGreaterEqual(adj["c4d5"], SCRAMBLE_TUNNEL_TARGET_CAPTURE_CP)
        self.assertLess(adj["e1f2"], 0.0)
        self.assertGreater(adj["c4d5"] - adj["e1f2"], 150.0)

    def test_focus_augments_root_candidates_with_directional_move(self):
        board = chess.Board("4k3/8/8/3n4/2P5/8/8/4K3 w - - 0 1")
        probs = {"e1f2": 0.5, "c4d5": 0.3, "c4c5": 0.2}
        focus = {
            "kind": "hunt",
            "piece_sq": chess.C4,
            "target_sq": chess.D5,
            "created_ply": 0,
            "expires_ply": 10,
        }
        root = tunnel_vision.augment_root_moves(board, focus, probs, ["e1f2"])
        self.assertEqual(root[0], "e1f2")
        self.assertIn("c4d5", root)

    def test_downstream_pipeline_applies_tunnel_bonus_under_time_pressure(self):
        board = chess.Board("4k3/8/8/3n4/2P5/8/8/4K3 w - - 0 1")
        evals = {"c4d5": [20, 1], "e1f2": [20, 1], "e1d2": [20, 1]}
        probs = {"c4d5": 0.5, "e1f2": 0.3, "e1d2": 0.2}
        focus = {
            "kind": "hunt",
            "piece_sq": chess.C4,
            "target_sq": chess.D5,
            "created_ply": 0,
            "expires_ply": 10,
        }
        dials = {}
        for label, own_time in (("low_clock", 14), ("relaxed", 55)):
            eng = _engine(base_initial_time=60, own_time=own_time)
            eng.tunnel_focus = dict(focus)
            _priced, _liq, _lb, progress, _prior = (
                human_search._apply_downstream_pricing_and_bonuses(
                    eng, board, "midgame", {k: list(v) for k, v in evals.items()},
                    probs, prior_weight=0.0,
                )
            )
            dials[label] = progress.get("c4d5", 0.0) - progress.get("e1f2", 0.0)
        self.assertGreater(dials["low_clock"] - dials["relaxed"], 150.0)


if __name__ == "__main__":
    unittest.main()
