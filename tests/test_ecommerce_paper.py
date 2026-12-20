from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from scripts.benchmark_ecommerce_paper import prepare_features, splits


class EcommercePaperTests(unittest.TestCase):
    def test_chronological_split_does_not_separate_equal_timestamps(self):
        timestamp = pd.Series(pd.date_range("2024-01-01", periods=20, freq="h"))
        timestamp.iloc[16] = timestamp.iloc[15]
        rows = pd.DataFrame({"purchase_time": timestamp})
        labels = np.tile([0, 1], 10)

        results = splits(rows, labels)

        train, test = results["chronological"]
        self.assertEqual(len(train), 17)
        self.assertLess(timestamp.iloc[train].max(), timestamp.iloc[test].min())
        random_train, random_test = results["stratified_random"]
        self.assertEqual(len(random_train), 16)
        self.assertEqual(labels[random_test].sum(), 2)
        self.assertEqual(len(np.intersect1d(random_train, random_test)), 0)

    def test_paper_dataset_keeps_authentication_fields_and_excludes_ids_and_labels(self):
        columns = ("transaction_id,user_id,account_age_days,total_transactions_user,avg_amount_user,amount,"
                   "country,bin_country,channel,merchant_category,promo_used,avs_match,cvv_result,three_ds_flag,"
                   "transaction_time,shipping_distance_km,is_fraud\n")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "transactions.csv"
            path.write_text(columns + "100,1,10,2,50,100,US,US,web,retail,0,1,0,1,2024-01-02 09:10,10,1\n"
                            "101,1,9,1,0,50,US,US,app,retail,0,1,1,1,2024-01-01 19:15,15,0\n",
                            encoding="utf-8")
            rows, features, categories = prepare_features(path, None)

        self.assertEqual(rows["class"].tolist(), [1, 0])
        self.assertEqual(features["purchase_hour"].tolist(), [9, 19])
        self.assertEqual(features["amount_to_mean_card"].iloc[0], 2)
        self.assertTrue(pd.isna(features["amount_to_mean_card"].iloc[1]))
        self.assertTrue({"avs_match", "cvv_result", "three_ds_flag"} <= set(features))
        self.assertFalse({"is_fraud", "class", "user_id", "transaction_id"} & set(features))
        self.assertIn("channel", categories)
