"""Guards the full-game position history the client feeds the engine.

DYNAMIC_INFO["fens"] is capped at FEN_NO_CAP (8), which cannot span the
12-ply cycle that drew a won game on 2026-09-05. reconcile_position_history
rebuilds the uncapped history by absorbing that rolling window, so this pins
the splice: normal advance, the two-ply jump a premove pair produces, a
window that has not moved, and the history wipe an unlinkable scan causes.

The awkward case is a repetition, which is the whole point of the thing: the
window then contains keys that already appear earlier in the history, so a
short accidental overlap always exists and matching longest-first is what
keeps the splice in the right place.
"""
import unittest

from common.utils import reconcile_position_history


class TestReconcilePositionHistory(unittest.TestCase):

    def test_first_window_seeds_the_history(self):
        history = []
        reconcile_position_history(history, ["a", "b", "c"])
        self.assertEqual(history, ["a", "b", "c"])

    def test_unchanged_window_is_a_no_op(self):
        history = ["a", "b", "c", "d"]
        reconcile_position_history(history, ["b", "c", "d"])
        self.assertEqual(history, ["a", "b", "c", "d"])

    def test_single_ply_advance(self):
        history = ["a", "b", "c", "d"]
        reconcile_position_history(history, ["c", "d", "e"])
        self.assertEqual(history, ["a", "b", "c", "d", "e"])

    def test_two_ply_advance(self):
        """ A premove pair resolves both plies between two scans. """
        history = ["a", "b", "c", "d"]
        reconcile_position_history(history, ["d", "e", "f"])
        self.assertEqual(history, ["a", "b", "c", "d", "e", "f"])

    def test_history_wipe_appends_without_duplicating(self):
        """ An unlinkable scan resets the window to a single unrelated fen.
            We lose the plies in between (under-counting repetitions, the
            safe direction) but must not corrupt what we already have. """
        history = ["a", "b", "c"]
        reconcile_position_history(history, ["z"])
        self.assertEqual(history, ["a", "b", "c", "z"])

    def test_repetition_splices_at_the_longest_overlap(self):
        """ The case this exists for. The window's keys already appear
            earlier, so a short overlap matches in the wrong place; taking
            the longest one keeps the count honest. """
        history = ["s", "A", "B", "A", "B"]
        reconcile_position_history(history, ["A", "B", "A"])
        self.assertEqual(history, ["s", "A", "B", "A", "B", "A"])
        self.assertEqual(history.count("A"), 3)

    def test_full_shuffle_reaches_three_occurrences(self):
        """ End to end over the 2026-09-05 cycle shape, with the window
            capped at 8 exactly as the client caps it. Black to move in the
            loop position (P) must be seen three times. """
        cycle = ["P", "q", "N", "r"] * 3
        history = []
        window = []
        for key in ["open1", "open2"] + cycle:
            window = (window + [key])[-8:]
            reconcile_position_history(history, window)
        self.assertEqual(history.count("P"), 3)
        self.assertEqual(history, ["open1", "open2"] + cycle)

    def test_empty_window_leaves_history_alone(self):
        history = ["a", "b"]
        reconcile_position_history(history, [])
        self.assertEqual(history, ["a", "b"])


if __name__ == "__main__":
    unittest.main()
