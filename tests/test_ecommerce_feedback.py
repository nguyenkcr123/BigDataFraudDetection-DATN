import unittest

import numpy as np
import pandas as pd

from scripts.benchmark_ecommerce_feedback import known_history, lookup_country


class EcommerceFeedbackTests(unittest.TestCase):
    def test_feedback_excludes_future_simultaneous_and_held_out_labels(self):
        keys = pd.Series(["device"] * 5)
        outcomes = np.array([1, 0, 1, 1, 0])
        history = known_history(keys, np.arange(1, 6), np.array([3, 2, 3, 5, 5]), outcomes,
                                np.array([True, True, False, True, False]), "device")

        self.assertEqual(history["device_known_outcomes"].tolist(), [0, 0, 1, 2, 2])
        self.assertEqual(history["device_known_fraud"].tolist(), [0, 0, 0, 1, 1])

    def test_country_lookup_uses_inclusive_ranges_and_leaves_gaps_unknown(self):
        ranges = pd.DataFrame({"lower_bound_ip_address": [20, 0], "upper_bound_ip_address": [29, 9],
                               "country": ["B", "A"]})
        addresses = pd.Series(["-1", "9.9", "10", "20", "29", "30", None])

        self.assertEqual(lookup_country(addresses, ranges).tolist(),
                         ["unknown", "A", "unknown", "B", "B", "unknown", "unknown"])
