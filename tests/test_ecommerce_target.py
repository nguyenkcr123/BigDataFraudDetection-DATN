from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.benchmark_ecommerce_target import load_ecommerce, prior_activity, verification_outcomes


class EcommerceTargetTests(unittest.TestCase):
    def test_activity_excludes_same_timestamp_and_missing_keys(self):
        keys = pd.Series(["a", "a", "a", "b", "a", None, None])
        times = pd.to_datetime(["2015-01-01 10:00", "2015-01-01 10:00", "2015-01-01 11:00",
                                "2015-01-01 11:05", "2015-02-02 11:00", "2015-02-02 11:05",
                                "2015-02-02 11:10"]).to_numpy(dtype="datetime64[ns]").view(np.int64)
        history = prior_activity(keys, times, np.array([10.0, 30.0, 50.0, 16.0, 70.0, 3.0, 7.0]), "device")

        self.assertEqual(history["device_previous_purchases"].tolist(), [0, 0, 2, 0, 3, 0, 0])
        self.assertEqual(history["device_purchases_1h"].tolist(), [0, 0, 2, 0, 0, 0, 0])
        self.assertEqual(history["device_purchases_24h"].tolist(), [0, 0, 2, 0, 0, 0, 0])
        np.testing.assert_allclose(history["device_amount_to_mean_30d"], [np.nan, np.nan, 2.5, np.nan,
                                                                        np.nan, np.nan, np.nan])

    def test_late_or_missing_verification_remains_unavailable(self):
        rows = pd.DataFrame({"transaction_id": pd.Series(["a", "b", "c", "d"], dtype="string"),
                             "purchase_time": pd.to_datetime(["2024-01-01T10:00Z"] * 4, utc=True)})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "verification.csv"
            path.write_text("transaction_id,verification_result,verification_available_at,decision_at\n"
                            "a,passed,2024-01-01T10:01Z,2024-01-01T10:02Z\n"
                            "b,passed,2024-01-01T10:03Z,2024-01-01T10:02Z\n"
                            "c,failed,2024-01-01T10:01Z,2024-01-01T10:02Z\n", encoding="utf-8")

            observed = verification_outcomes(rows, path)

        self.assertEqual(observed.tolist(), ["passed", "unavailable", "failed", "unavailable"])

    def test_checkout_context_observes_timestamp_and_fractional_ip_tokens(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "ecommerce.csv"
            path.write_text("user_id,device_id,ip_address,signup_time,purchase_time,purchase_value,source,browser,"
                            "class,avs_result,checkout_context_at\n"
                            "1,a,1234.56,2024-01-01 09:00,2024-01-01 10:00,25,SEO,Chrome,0,match,2024-01-01 09:59\n"
                            "2,b,1234.56,2024-01-01 09:00,2024-01-01 11:00,45,SEO,Chrome,1,fail,2024-01-01 11:01\n",
                            encoding="utf-8")

            _, _, context = load_ecommerce(path)

        self.assertEqual(context["ip_previous_purchases"].tolist(), [0, 1])
        self.assertEqual(context["avs_result"].tolist(), ["match", "missing_checkout_signal"])
