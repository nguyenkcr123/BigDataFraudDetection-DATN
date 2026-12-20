from datetime import datetime
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pandas as pd

from scripts.ecommerce_checkout import CHECKOUT_CATEGORICAL, CHECKOUT_NUMERIC, checkout_features
from scripts.producer import events


class EcommerceCheckoutTests(unittest.TestCase):
    def test_replay_orders_events_preserves_inputs_and_respects_holdout_start(self):
        columns = (*CHECKOUT_NUMERIC, *CHECKOUT_CATEGORICAL, "transaction_time", "transaction_id", "user_id", "is_fraud")
        numeric = ("20", "6", "50", "100", "11.5", "0", "1", "0", "1")
        categories = ("US", "US", "web", "retail")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "checkout.csv"
            path.write_text(",".join(columns) + "\n" + "\n".join(
                ",".join((*numeric, *categories, timestamp, identifier, "user-1", "1"))
                for timestamp, identifier in (("2024-01-03T01:00:00+00:00", "later"),
                                              ("2024-01-02T09:00:00+07:00", "earlier"))
            ), encoding="utf-8")
            all_events = list(events("checkout", path))
            holdout = list(events("checkout", path, min_purchase_time=datetime(2024, 1, 3)))

        self.assertEqual([item["checkout_transaction_id"] for item in all_events], ["earlier", "later"])
        self.assertEqual([item["checkout_transaction_id"] for item in holdout], ["later"])
        self.assertEqual(all_events[0]["transaction_time"], "2024-01-02T02:00:00+00:00")
        self.assertEqual(all_events[0]["shipping_distance_km"], 11.5)
        self.assertEqual(all_events[0]["cvv_result"], 0)
        self.assertEqual(all_events[0]["type"], "ECOMMERCE")
        self.assertEqual(all_events[0]["isFraud"], 1)
        self.assertEqual(json.loads(json.dumps(all_events[0], allow_nan=False)), all_events[0])
        features = checkout_features(pd.DataFrame(all_events))
        self.assertEqual(features["purchase_hour"].tolist(), [2, 1])
        self.assertEqual(features["amount_to_mean_card"].tolist(), [2, 2])
        self.assertNotIn("isFraud", features.columns)
