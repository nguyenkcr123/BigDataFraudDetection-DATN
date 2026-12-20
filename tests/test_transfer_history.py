import unittest

import numpy as np
import pandas as pd

from scripts.benchmark_transfer_history import threshold_at_fpr, transfer_features


class TransferHistoryTests(unittest.TestCase):
    def test_history_uses_earlier_events_and_preserves_input_order(self):
        events = pd.DataFrame({
            "sender": ["B", "A", "A", "A", "A", "A"],
            "beneficiary": ["X", "X", "X", "X", "Y", "X"],
            "timestamp": pd.to_datetime([
                "2024-01-01 10:00", "2024-01-01 11:00", "2024-01-01 10:00",
                "2024-01-01 10:00", "2024-01-01 11:00", "2024-02-02 12:00",
            ]),
            "amount": [8.0, 100.0, 10.0, 30.0, 20.0, 50.0],
        })

        result = transfer_features(events)

        self.assertEqual(result["amount"].tolist(), events["amount"].tolist())
        self.assertEqual(result["new_beneficiary"].tolist(), [1, 0, 1, 1, 1, 0])
        self.assertEqual(result["sender_transfers_1h"].tolist(), [0, 2, 0, 0, 2, 0])
        np.testing.assert_allclose(result["amount_to_sender_median_30d"],
                                   [np.nan, 5.0, np.nan, np.nan, 1.0, np.nan])

    def test_fpr_threshold_does_not_split_tied_negative_scores(self):
        labels = np.array([0, 0, 0, 0, 1])
        scores = np.array([0.1, 0.2, 0.5, 0.5, 0.8])

        threshold = threshold_at_fpr(labels, scores, budget=0.25)

        self.assertEqual((scores >= threshold).tolist(), [False, False, False, False, True])
