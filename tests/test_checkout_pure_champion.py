import unittest

import numpy as np
import pandas as pd

from scripts.checkout_features_v2 import (
    GenerativeBayesCheckoutClassifier,
    build_checkout_features_v2,
    build_checkout_features_v3,
    compute_causal_user_stream_features,
)
from scripts.checkout_neural_backbones import TabularPLRResNetClassifier
from scripts.checkout_pure_champion import (
    _rf_laplace_proba,
    combine_pure_scores,
)
from scripts.ecommerce_checkout import CHECKOUT_CATEGORICAL, CHECKOUT_NUMERIC
from scripts.generate_checkout_data import generate_checkout_dataset


class _DummyRF:
    n_estimators = 200

    def __init__(self, probs):
        self._p = np.asarray(probs, dtype=np.float64)

    def predict_proba(self, X):
        return np.column_stack([1.0 - self._p, self._p])


class CheckoutPureChampionTests(unittest.TestCase):
    def test_synthetic_generator_matches_checkout_schema_and_bounds(self):
        df = generate_checkout_dataset(n_users=40, seed=123, boundary_focus=0.2)
        expected = {
            "transaction_id", "user_id", "transaction_time", "is_fraud",
            *CHECKOUT_NUMERIC, *CHECKOUT_CATEGORICAL,
        }
        self.assertEqual(set(df.columns), expected)
        self.assertGreaterEqual(len(df), 40 * 40)
        self.assertEqual(set(df["is_fraud"].unique()), {0, 1})
        self.assertTrue((df.loc[df["is_fraud"] == 0, "amount"] >= 5.0).all())
        self.assertTrue(np.isfinite(df[list(CHECKOUT_NUMERIC)].to_numpy()).all())

    def test_stateless_features_are_identical_single_row_vs_batch_and_handle_missing(self):
        df = generate_checkout_dataset(n_users=10, seed=77)
        X_batch, layout = build_checkout_features_v2(df, include_causal_stream=False)
        X_single, _ = build_checkout_features_v2(df.iloc[[5]].drop(columns=["user_id"]), layout=layout)
        np.testing.assert_allclose(X_single[0], X_batch[5], rtol=0, atol=1e-6)

        with_nan = df.iloc[:3].copy()
        with_nan.loc[with_nan.index[0], "avs_match"] = np.nan
        with_nan.loc[with_nan.index[1], "country"] = None
        X_nan, _ = build_checkout_features_v2(with_nan, layout=layout)
        self.assertTrue(np.isfinite(X_nan).all())
        self.assertEqual(float(X_nan[0, -1]), 1.0)

    def test_causal_stream_excludes_current_tied_and_future_events(self):
        rows = pd.DataFrame({
            "user_id": [1, 1, 1, 2],
            "transaction_time": [
                "2024-05-02T00:00:00Z",
                "2024-05-01T00:00:00Z",
                "2024-05-01T00:00:00Z",
                "2024-05-01T00:00:00Z",
            ],
            "amount": [100.0, 2.5, 60.0, 50.0],
            "avg_amount_user": [80.0, 80.0, 80.0, 50.0],
            "shipping_distance_km": [100.0, 100.0, 100.0, 100.0],
            "avs_match": [1, 0, 1, 1],
            "cvv_result": [1, 0, 1, 1],
            "three_ds_flag": [1, 0, 1, 1],
            "country": ["US", "US", "US", "US"],
            "bin_country": ["US", "US", "US", "US"],
        })
        cs = compute_causal_user_stream_features(rows)
        self.assertEqual(cs[:, 0].tolist(), [1.0, 0.0, 0.0, 0.0])
        self.assertEqual(float(cs[0, 2]), 1.0)
        self.assertEqual(cs[1:, 2].tolist(), [0.0, 0.0, 0.0])

    def test_generative_bayes_causality_and_v3_features(self):
        train_df = generate_checkout_dataset(n_users=80, seed=321)
        eb = GenerativeBayesCheckoutClassifier().fit(train_df)
        _, layout = build_checkout_features_v2(train_df, include_causal_stream=True)

        # Single-row without user_id or is_fraud must score cleanly and equal stateless posterior
        single = train_df.iloc[[10]].drop(columns=["user_id", "is_fraud"])
        c_single = eb.predict_components(single)
        np.testing.assert_allclose(c_single["p_causal"], c_single["p_stateless"], rtol=0, atol=1e-9)
        X_v3 = build_checkout_features_v3(single, layout, c_single)
        self.assertEqual(X_v3.shape, (1, 106))
        self.assertTrue(np.isfinite(X_v3).all())

        # Appending future anomalies must NOT change causal prediction for earlier timestamps
        u_rows = train_df[train_df["user_id"] == train_df["user_id"].iloc[0]].sort_values("transaction_time").head(5).copy()
        c_before = eb.predict_components(u_rows.iloc[:3])["p_causal"]
        mutated = u_rows.copy()
        mutated.loc[mutated.index[3:], "amount"] = 1.50
        mutated.loc[mutated.index[3:], "avs_match"] = 0
        mutated.loc[mutated.index[3:], "cvv_result"] = 0
        mutated.loc[mutated.index[3:], "three_ds_flag"] = 0
        c_after = eb.predict_components(mutated)["p_causal"][:3]
        np.testing.assert_allclose(c_before, c_after, rtol=0, atol=1e-12)

    def test_pure_numpy_neural_inference_and_score_combination(self):
        rng = np.random.default_rng(9)
        X = rng.standard_normal((256, 52)).astype(np.float32)
        y = (X[:, 0] + X[:, 1] > 1.2).astype(np.float32)
        clf = TabularPLRResNetClassifier(
            n_continuous=20, n_frequencies=4, hidden_dim=32, n_blocks=1, epochs=3, batch_size=128, seed=9,
        ).fit(X, y)
        probs = clf.predict_proba(X[:16])
        self.assertEqual(probs.shape, (16, 2))
        np.testing.assert_allclose(probs.sum(axis=1), np.ones(16), atol=1e-6)
        self.assertTrue(((probs >= 0.0) & (probs <= 1.0)).all())

        combined = combine_pure_scores(
            {"a": np.array([0.1, 0.9]), "b": np.array([0.2, 0.8])},
            {"backbone_order": ["a", "b"], "weights": [0.6, 0.4], "logit_scale": 1.0, "logit_mix_alpha": 0.65},
        )
        self.assertEqual(combined.shape, (2,))
        self.assertLess(combined[0], 0.2)
        self.assertGreater(combined[1], 0.8)

    def test_rf_laplace_smoothing_and_eb_upper_logit_cap(self):
        rf_p = _rf_laplace_proba(_DummyRF([0.0, 0.5, 1.0]), np.zeros((3, 4)))
        self.assertTrue(np.all(np.diff(rf_p) > 0.0))
        self.assertGreater(rf_p[0], 0.0)
        self.assertLess(rf_p[-1], 1.0)
        np.testing.assert_allclose(rf_p[0], 0.022 / 201.0, rtol=0, atol=1e-12)

        scores_uncapped = combine_pure_scores(
            {
                "generative_eb_causal": np.array([0.02, 0.999999]),
                "lightgbm_highbin": np.array([0.02, 0.50]),
            },
            {
                "backbone_order": ["generative_eb_causal", "lightgbm_highbin"],
                "weights": [0.5, 0.5],
                "logit_scale": 1.0,
                "logit_mix_alpha": 0.65,
            },
        )
        scores_capped = combine_pure_scores(
            {
                "generative_eb_causal": np.array([0.02, 0.999999]),
                "lightgbm_highbin": np.array([0.02, 0.50]),
            },
            {
                "backbone_order": ["generative_eb_causal", "lightgbm_highbin"],
                "weights": [0.5, 0.5],
                "logit_scale": 1.0,
                "logit_mix_alpha": 0.65,
                "eb_upper_logit_cap": 6.0,
            },
        )
        # Low-probability region (logit <= 2.5) is untouched by eb_upper_logit_cap
        np.testing.assert_allclose(scores_capped[0], scores_uncapped[0], rtol=0, atol=1e-12)
        # Extreme upper EB logits are softly attenuated rather than overriding tree disagreement
        self.assertLess(scores_capped[1], scores_uncapped[1])
        self.assertGreater(scores_capped[1], 0.8)


if __name__ == "__main__":
    unittest.main()
