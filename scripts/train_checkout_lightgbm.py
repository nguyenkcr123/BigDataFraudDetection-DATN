"""Train and publish the chronological Ecommerce Checkout models."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import OneHotEncoder

from scripts.benchmark_fraud import evaluate, file_sha256
from scripts.ecommerce_checkout import (
    CHECKOUT_CATEGORICAL, CHECKOUT_MODEL_NUMERIC, CHECKOUT_NUMERIC, CHECKOUT_SOURCE,
    checkout_comparison_scores, checkout_estimators, checkout_features,
)


DEFAULT_DATA = Path("data/external/ecommerce_fraud_first_100k.csv")
THRESHOLD = 0.5


def test_examples(test, probabilities):
    votes = np.sum([scores >= THRESHOLD for scores in probabilities.values()], axis=0)
    fraud = test["is_fraud"].eq(1).to_numpy()
    sample_columns = ["transaction_id", "is_fraud", "transaction_time", *CHECKOUT_NUMERIC, *CHECKOUT_CATEGORICAL]
    examples = {}
    for name, select in (
        ("fraud", fraud & (votes == len(probabilities))),
        ("normal", ~fraud & (votes == 0)),
        ("disagreement", (votes > 0) & (votes < len(probabilities))),
    ):
        if select.any():
            sample = test.loc[select, sample_columns].iloc[0].to_dict()
            examples[name] = {key: None if pd.isna(value) else value for key, value in sample.items()}
    return examples


def train(input_path, output, workers):
    import lightgbm

    raw = pd.read_csv(input_path)
    times = pd.to_datetime(raw["transaction_time"], utc=True, errors="raise")
    cutoff = times.sort_values(kind="stable").iloc[int(len(raw) * 0.8) - 1]
    train_mask = times.le(cutoff)
    labels = raw["is_fraud"]
    if set(labels[train_mask]) != {0, 1} or set(labels[~train_mask]) != {0, 1}:
        raise ValueError("Checkout train and test must each contain both labels")
    features = checkout_features(raw)
    preprocessing = ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), list(CHECKOUT_MODEL_NUMERIC)),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), list(CHECKOUT_CATEGORICAL)),
    ], sparse_threshold=1.0)
    training = preprocessing.fit_transform(features.loc[train_mask])
    testing = preprocessing.transform(features.loc[~train_mask])
    models = checkout_estimators(workers)
    for model in models.values():
        model.fit(training, labels[train_mask])
    booster = models.pop("lightgbm").booster_
    models["random_forest"].n_jobs = 1
    bundle = {
        "source": CHECKOUT_SOURCE, "version": uuid4().hex, "threshold": THRESHOLD,
        "lightgbm_version": lightgbm.__version__, "model_text": booster.model_to_string(),
        "sklearn_version": sklearn.__version__, "comparison_models": models,
        "medians": preprocessing.named_transformers_["numeric"].statistics_.astype(float).tolist(),
        "categories": [[None if pd.isna(value) else str(value) for value in column]
                       for column in preprocessing.named_transformers_["categorical"].categories_],
    }
    test = raw.loc[~train_mask]
    truth = labels[~train_mask]
    probabilities = checkout_comparison_scores(bundle, test)
    original = {name: model.predict_proba(testing)[:, 1] for name, model in models.items()}
    original["lightgbm"] = booster.predict(testing, num_threads=workers)
    metrics = {}
    for name, scores in probabilities.items():
        np.testing.assert_allclose(scores, original[name], atol=1e-12, rtol=0)
        result = evaluate(truth, scores >= THRESHOLD)
        metrics[name] = {**result, "accuracy": (result["tp"] + result["tn"]) / len(test),
                         "average_precision": float(average_precision_score(truth, scores))}
    report = {
        "dataset": str(input_path), "data_sha256": file_sha256(input_path), "model_version": bundle["version"],
        "lightgbm_version": lightgbm.__version__, "threshold": THRESHOLD,
        "train_until": cutoff.isoformat(), "test_start": times.loc[~train_mask].min().isoformat(),
        "counts": {"train": {"transactions": int(train_mask.sum()), "fraud": int(labels[train_mask].sum())},
                   "test": {"transactions": len(test), "fraud": int(labels[~train_mask].sum())}},
        "metrics": metrics,
    }
    bundle["evaluation"] = report
    bundle["examples"] = test_examples(test, probabilities)
    output.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=output, delete=False) as stream:
            temporary = Path(stream.name)
            joblib.dump(bundle, stream, compress=3)
        os.replace(temporary, output / "checkout.joblib")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    (output / "checkout_metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    train(args.input, args.output_dir, args.workers)


if __name__ == "__main__":
    main()
