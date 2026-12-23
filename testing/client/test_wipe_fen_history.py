"""Regression: a scan history wipe must not lose the engine's move history.

2026-12-23 session (policy_m2b_full.pt): two linking-move failures (57.3s,
66.4s) reset DYNAMIC_INFO["fens"] to a single position and last_moves to [].
The next engine calls arrived with fens=2, last_moves=1, so the M2 policy
net got hist of length 1 instead of 4 and 1 previous board instead of 2.
Measured on that position: TV distance 0.445 against the full-context
distribution, and a different top move.

The client now records the pre-wipe window (extended by the new fen, linked
with link_fen_chain) as "fens_history", and the engine keeps its own
remembered chain (state.update_info + human_move_logic._context_for) so the
model still sees the longer history. Linking itself is untouched: "fens"
still holds the wiped window.
"""
import sys
import unittest
from unittest.mock import MagicMock

# clients.mp_original instantiates Engine() and CustomCursor() at module
# level; stub the display/torch-bound modules so the import works headless.
for mod in ("engine", "common.custom_cursor", "pyautogui"):
    sys.modules.setdefault(mod, MagicMock())

import chess

import clients.mp_original as mp
from clients.mp_original import _record_fen_history_for_wipe, link_fen_chain
from engine_components.prob_models import position_history_from_fens

# Pre-wipe window from logs/sessions/2026-12-23_15-41-40/errors/
# linking_move_error_15-42-37_885_context.txt (all_tracked_fens), ending at
# the last good position before the wipe.
PRE_WIPE = [
    'r1bq1rk1/pp2ppbp/2p2np1/6B1/3PB3/2P2N2/PP2QPPP/R3K2R w KQ - 4 11',
    'r1bq1rk1/pp2ppbp/2p2np1/6B1/3P4/2PB1N2/PP2QPPP/R3K2R b KQ - 5 11',
    'r2q1rk1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/R3K2R w KQ - 6 12',
    'r2q1rk1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/2KR3R b - - 7 12',
    'r2qr1k1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N2/PP2QPPP/2KR3R w - - 8 13',
    'r2qr1k1/pp2ppbp/2p2np1/6B1/3P2b1/2PB1N1P/PP2QPP1/2KR3R b - - 0 13',
    'r2qr1k1/pp2ppbp/2p1bnp1/6B1/3P4/2PB1N1P/PP2QPP1/2KR3R w - - 1 14',
]
# The adopted fen after the turn-flip correction (Kc1-b1, black to move).
NEW_AFTER_WIPE = (
    'r2qr1k1/pp2ppbp/2p1bnp1/6B1/3P4/2PB1N1P/PP2QPP1/1K1R3R b - - 2 14')


class TestLinkFenChain(unittest.TestCase):

    def test_incident_window_survives_the_wipe(self):
        """The 57.3s chain keeps all 8 fens and 4 moves of history."""
        chain = link_fen_chain(PRE_WIPE + [NEW_AFTER_WIPE])
        self.assertEqual(len(chain), len(PRE_WIPE) + 1)
        self.assertEqual(chain[-1], NEW_AFTER_WIPE)
        hist = position_history_from_fens(chess.Board(NEW_AFTER_WIPE), chain)
        self.assertEqual(len(hist), 4)
        self.assertEqual((hist[-1]["from"], hist[-1]["to"]),
                         (chess.C1, chess.B1))

    def test_turn_flip_variant_is_used_to_keep_the_chain(self):
        # the debug context's now_fen carries the pre-flip turn (white to
        # move); link_fen_chain probes the other side to move and keeps the
        # leftover chain, ending at the scraped fen itself.
        bad = 'r2qr1k1/pp2ppbp/2p1bnp1/6B1/3P4/2PB1N1P/PP2QPP1/1K1R3R w - - 0 15'
        chain = link_fen_chain(PRE_WIPE + [bad])
        self.assertEqual(len(chain), len(PRE_WIPE) + 1)
        self.assertEqual(chain[-1], bad)

    def test_unreachable_fen_starts_a_new_chain(self):
        """A genuinely unlinkable fen starts a new chain at that fen."""
        far = '8/8/8/8/8/8/4K3/4k3 w - - 0 1'
        chain2 = link_fen_chain(PRE_WIPE + [far])
        self.assertEqual(chain2, [far])

    def test_empty_input(self):
        self.assertEqual(link_fen_chain([]), [])

    def test_already_a_chain_is_unchanged(self):
        self.assertEqual(link_fen_chain(PRE_WIPE), PRE_WIPE)


class TestRecordFenHistoryForWipe(unittest.TestCase):

    def setUp(self):
        self._saved = mp.DYNAMIC_INFO.get("fens_history")
        mp.DYNAMIC_INFO.pop("fens_history", None)

    def tearDown(self):
        if self._saved is None:
            mp.DYNAMIC_INFO.pop("fens_history", None)
        else:
            mp.DYNAMIC_INFO["fens_history"] = self._saved

    def test_first_wipe_records_the_pre_wipe_window(self):
        _record_fen_history_for_wipe(PRE_WIPE, NEW_AFTER_WIPE)
        fh = mp.DYNAMIC_INFO["fens_history"]
        self.assertEqual(len(fh), len(PRE_WIPE) + 1)
        self.assertEqual(fh[-1], NEW_AFTER_WIPE)

    def test_second_wipe_extends_the_earlier_chain(self):
        _record_fen_history_for_wipe(PRE_WIPE, NEW_AFTER_WIPE)
        # a later wipe whose fresh window is only [NEW_AFTER_WIPE, next]
        nxt = chess.Board(NEW_AFTER_WIPE)
        nxt.push_uci("g8h8")
        _record_fen_history_for_wipe([NEW_AFTER_WIPE], nxt.fen())
        fh = mp.DYNAMIC_INFO["fens_history"]
        self.assertEqual(len(fh), len(PRE_WIPE) + 2)
        self.assertEqual(fh[-1], nxt.fen())


if __name__ == "__main__":
    unittest.main()
