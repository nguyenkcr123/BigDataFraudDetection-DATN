import unittest

import numpy as np
import pandas as pd

from scripts.checkout_hybrid import adjusted_checkout_scores, checkout_history, checkout_rule_masks


class CheckoutHybridRuleTests(unittest.TestCase):
    def test_missing_verification_is_not_a_failed_check(self):
        rows = pd.DataFrame({
            "avs_match": pd.Series([0, None, 1], dtype="Int64"),
            "cvv_result": pd.Series([0, None, 1], dtype="Int64"),
            "three_ds_flag": pd.Series([0, None, 1], dtype="Int64"),
            "country": ["US", None, "US"],
            "bin_country": ["CA", None, "US"],
            "account_age_days": [10, None, 180],
            "avg_amount_user": [30, 0, 30],
            "amount": [100, 100, 100],
        })
        masks = checkout_rule_masks(rows)
        self.assertEqual(masks["both_checks_failed"].tolist(), [True, False, False])
        self.assertEqual(masks["foreign_card_without_3ds"].tolist(), [True, False, False])
        self.assertEqual(masks["both_checks_passed_with_3ds"].tolist(), [False, False, True])
        self.assertFalse(any(mask.iloc[1] for mask in masks.values()))

    def test_adjustments_can_only_flip_scores_near_cutoff(self):
        scores = np.array([0.20, 0.48, 0.52, 0.85])
        masks = {"risk": [True, True, False, False], "trusted": [False, False, True, True]}
        adjusted = adjusted_checkout_scores(scores, masks, risk_rule="risk", boost=0.04,
                                             trusted_rule="trusted", penalty=0.04)
        self.assertEqual((adjusted >= 0.5).tolist(), [False, True, False, True])
        self.assertEqual(scores.tolist(), [0.20, 0.48, 0.52, 0.85])

    def test_history_excludes_current_tied_and_future_transactions(self):
        rows = pd.DataFrame({
            "user_id": [7, 7, 7, 8],
            "transaction_time": ["2024-01-02T00:00:00Z", "2024-01-01T00:00:00Z",
                                 "2024-01-01T00:00:00Z", "2024-01-01T00:00:00Z"],
            "amount": [100, 10, 30, 1000],
            "country": ["CA", "US", "CA", "CA"],
            "channel": ["web", "web", "app", "web"],
        })
        history = checkout_history(rows)
        self.assertEqual(history["count"].tolist(), [2, 0, 0, 0])
        self.assertEqual(history["last_day"].tolist(), [2, 0, 0, 0])
        self.assertEqual(history["mean_amount"].iloc[0], 20.0)
        self.assertEqual(history["same_country"].tolist(), [1, 0, 0, 0])
        self.assertEqual(history["same_channel"].tolist(), [1, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
