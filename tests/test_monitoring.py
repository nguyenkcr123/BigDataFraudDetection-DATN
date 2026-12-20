import unittest

from app.monitoring import recall_has_dropped, score_psi


class MonitoringTests(unittest.TestCase):
    def test_score_distribution_needs_enough_observations_in_both_windows(self):
        self.assertIsNone(score_psi([99, 0], [100, 0]))
        self.assertEqual(score_psi([80, 20], [80, 20]), 0)
        self.assertGreater(score_psi([100, 0], [0, 100]), .25)

    def test_recall_warning_requires_a_sustained_drop_with_labels(self):
        self.assertFalse(recall_has_dropped(10, 10, 0, 10))
        self.assertFalse(recall_has_dropped(30, 100, 28, 100))
        self.assertTrue(recall_has_dropped(14, 50, 0, 261))
        self.assertFalse(recall_has_dropped(0, 261, 14, 50))
