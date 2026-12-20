import csv
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts.ecommerce_data import ecommerce_events
from scripts.generate_demo_data import generate
from scripts.fraud_features import features, full_drain_rule
from scripts.producer import events


class DatasetReplayTests(unittest.TestCase):
    def test_paysim_pre_does_not_require_later_balances_or_labels(self):
        before = pd.DataFrame({
            "amount": [50.0, 40.0], "type": ["TRANSFER", "CASH_OUT"],
            "oldbalanceOrg": [50.0, 50.0], "oldbalanceDest": [20.0, 10.0],
        })
        after = before.assign(newbalanceOrig=[99.0, 0.0], newbalanceDest=[-3.0, 12.0], isFraud=[0, 1])
        pd.testing.assert_frame_equal(features(before, "paysim_pre"), features(after, "paysim_pre"))
        self.assertEqual(full_drain_rule(before).tolist(), [True, False])

    def test_ecommerce_holdout_preserves_past_history_but_excludes_timestamp_ties(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ecommerce.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow([
                    "user_id", "device_id", "purchase_time", "signup_time",
                    "purchase_value", "source", "browser", "class",
                ])
                for user, date, label in [(3, 3, 1), (1, 2, 0), (2, 3, 0), (4, 4, 1)]:
                    writer.writerow([
                        user, "shared", f"2015-01-0{date} 00:00:00", "2015-01-01 00:00:00",
                        30, "SEO", "Chrome", label,
                    ])
            rows = list(events("ecommerce", path, min_purchase_time=datetime(2015, 1, 3)))

        self.assertEqual([row["device_previous_purchases"] for row in rows], [1, 1, 3])
        self.assertEqual([row["nameOrig"] for row in rows], ["ECO3", "ECO2", "ECO4"])
        self.assertEqual(rows[0]["account_age_seconds"], 172800)
        self.assertNotIn("oldbalanceOrg", rows[0])

    def test_ecommerce_history_counts_only_prior_activity_inside_windows(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ecommerce.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow([
                    "user_id", "device_id", "ip_address", "purchase_time", "signup_time",
                    "purchase_value", "source", "browser", "class",
                ])
                events_data = [
                    ("shared", "a", "2015-01-01 00:00:00"),
                    ("shared", "b", "2015-01-01 23:00:00"),
                    ("shared", "a", "2015-01-02 00:00:00"),
                    ("shared", "a", "2015-01-02 00:00:00"),
                    ("different", "a", "2015-01-02 00:01:00"),
                    ("", "", "2015-01-02 00:01:00"),
                ]
                for user, (device, ip, purchase) in enumerate(events_data):
                    writer.writerow([user, device, ip, purchase, "2014-12-31 00:00:00", 30, "SEO", "Chrome", 0])
            rows = list(ecommerce_events(path, include_temporal_history=True))
            legacy = list(ecommerce_events(path))

        self.assertEqual([row["device_purchases_1h"] for row in rows], [0, 0, 1, 1, 0, 0])
        self.assertEqual([row["device_purchases_24h"] for row in rows], [0, 1, 2, 2, 0, 0])
        self.assertEqual([row["ip_purchases_1h"] for row in rows], [0, 0, 0, 0, 2, 0])
        self.assertEqual([row["ip_purchases_24h"] for row in rows], [0, 0, 1, 1, 2, 0])
        self.assertEqual(rows[2]["device_seconds_since_previous"], 3600)
        self.assertIsNone(rows[4]["device_seconds_since_previous"])
        self.assertNotIn("ip_address", rows[0])
        self.assertNotIn("device_id", rows[0])
        self.assertNotIn("ip_purchases_24h", legacy[0])

    def test_synthetic_replay_is_repeatable_and_has_two_configurable_phases(self):
        with TemporaryDirectory() as directory:
            a = Path(directory) / "a.csv"
            b = Path(directory) / "b.csv"
            generate(12, 0.0, 1.0, 42, a)
            generate(12, 0.0, 1.0, 42, b)
            self.assertEqual(a.read_bytes(), b.read_bytes())
            rows = list(events("synthetic", a))
        self.assertEqual([row["isFraud"] for row in rows], [0] * 6 + [1] * 6)
        self.assertTrue(all(row["nameOrig"].startswith("SYN") for row in rows))


if __name__ == "__main__":
    unittest.main()
