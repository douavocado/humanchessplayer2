"""Guards the re-evaluation optimism cap.

Human-filtered re-evaluation narrows the opponent to top human replies. When
the refutation is outside that shortlist, its score can be wildly optimistic
and used to replace the accurate full-width Stockfish eval. 68H56gkv (Black,
2026-12-20): full-width Qd6 = -410, but the top-3 human replies after Qd6
were Bxd5/Qf1/b3 -- the pin Qd2 ranked 10th -- so re-evaluation returned 0
and the bot played it, then lost the queen to Qxd6.
"""
import unittest

from common.search_constants import REEVAL_OPTIMISM_CAP_CP
from engine_components.human_move_logic import cap_re_evaluation_optimism


class TestCapReEvaluationOptimism(unittest.TestCase):

    def test_qd6_optimism_is_capped(self):
        priced, capped = cap_re_evaluation_optimism(
            {"e5d6": [0, 2]}, {"e5d6": -410})
        self.assertEqual(priced["e5d6"], [-410 + REEVAL_OPTIMISM_CAP_CP, 2])
        self.assertEqual(capped["e5d6"], (-410, 0, 2))

    def test_clouding_within_cap_is_untouched(self):
        priced, capped = cap_re_evaluation_optimism(
            {"a2a3": [80, 2]}, {"a2a3": 10})
        self.assertEqual(priced["a2a3"], [80, 2])
        self.assertFalse(capped)

    def test_downward_clouding_is_untouched(self):
        # Re-evaluation finding a resource against us is realistic; keep it.
        priced, capped = cap_re_evaluation_optimism(
            {"a2a3": [-180, 2]}, {"a2a3": 40})
        self.assertEqual(priced["a2a3"], [-180, 2])
        self.assertFalse(capped)

    def test_move_without_full_eval_is_untouched(self):
        priced, capped = cap_re_evaluation_optimism(
            {"h2h4": [900, 2]}, {})
        self.assertEqual(priced["h2h4"], [900, 2])
        self.assertFalse(capped)

    def test_exact_cap_boundary_allowed(self):
        priced, capped = cap_re_evaluation_optimism(
            {"h2h4": [100 + REEVAL_OPTIMISM_CAP_CP, 1]}, {"h2h4": 100})
        self.assertEqual(priced["h2h4"], [100 + REEVAL_OPTIMISM_CAP_CP, 1])
        self.assertFalse(capped)


if __name__ == "__main__":
    unittest.main()
