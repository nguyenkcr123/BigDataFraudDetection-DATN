"""Train and evaluate fraud detectors with chronological train/validation/test splits."""

import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import NamedTemporaryFile
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_recall_curve,
    precision_recall_fscore_support,
)
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from scripts.ecommerce_data import ecommerce_events
from scripts.fraud_features import CATEGORICAL, PAYSIM_INPUTS, PAYSIM_TYPES, features, full_drain_rule, scores


def load_splits(source, path, train_end_step, validation_end_step, *, include_temporal_history=False):
    if source == "paysim":
        usecols = [*PAYSIM_INPUTS, "step", "isFraud"]
        rows = pd.read_csv(path, usecols=usecols)
        rows = rows.loc[rows["type"].isin(PAYSIM_TYPES)]
        order, label = "step", "isFraud"
        train_end, validation_end = train_end_step, validation_end_step
    else:
        rows = pd.DataFrame.from_records(ecommerce_events(path, include_temporal_history=include_temporal_history))
        order, label = "purchase_time", "isFraud"
        timestamps = rows[order].sort_values()
        train_end = timestamps.iloc[int(len(rows) * 0.70) - 1]
        validation_end = timestamps.iloc[int(len(rows) * 0.85) - 1]

    bounds = rows[order]
    groups = {
        "train": rows.loc[bounds <= train_end],
        "validation": rows.loc[(bounds > train_end) & (bounds <= validation_end)],
        "test": rows.loc[bounds > validation_end],
    }
    for name, group in groups.items():
        if set(group[label].unique()) != {0, 1}:
            raise ValueError(f"{name} needs both classes. Check the data and split boundaries.")
    return groups, label, {
        "column": order, "train_end_inclusive": str(train_end),
        "validation_end_inclusive": str(validation_end),
    }


def file_sha256(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def choose_threshold(labels, values):
    precision, recall, thresholds = precision_recall_curve(labels, values)
    precision, recall = precision[:-1], recall[:-1]
    f1 = 2 * precision * recall / np.maximum(precision + recall, np.finfo(float).eps)
    return float(thresholds[np.argmax(f1)])


def evaluate(labels, predictions):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0,
    )
    return {
        "precision": float(precision), "recall": float(recall), "f1": float(f1),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
    }


def paysim_amount_type(rows):
    return np.column_stack([rows["amount"].to_numpy(), rows["type"].eq("TRANSFER").to_numpy()])


def ecommerce_high_recall(validation_labels, validation_scores, test_labels, test_scores):
    fraud_scores = np.sort(validation_scores[np.asarray(validation_labels) == 1])
    threshold = float(fraud_scores[-int(np.ceil(0.80 * len(fraud_scores)))])
    return {"threshold": threshold, **evaluate(test_labels, test_scores >= threshold)}


def train_and_evaluate(args):
    groups, label, boundaries = load_splits(
        args.source, args.input, args.train_end_step, args.validation_end_step,
    )
    train = groups["train"]
    normal = train.loc[train[label].eq(0)]
    normal = normal.sample(n=min(len(normal), args.max_train_normal), random_state=args.seed)
    sampled = pd.concat([normal, train.loc[train[label].eq(1)]]).sample(frac=1, random_state=args.seed)
    profile = "paysim_pre" if args.source == "paysim" else args.source
    frame = features(sampled, profile)
    categories = list(CATEGORICAL[args.source])
    preprocessing = ColumnTransformer([
        ("numeric", StandardScaler(), [name for name in frame.columns if name not in categories]),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])
    matrix = preprocessing.fit_transform(frame)
    labels = sampled[label].to_numpy()

    forest = RandomForestClassifier(
        n_estimators=80, max_depth=12, min_samples_leaf=3, class_weight="balanced",
        random_state=args.seed, n_jobs=args.workers,
    )
    forest.fit(matrix, labels)
    forest.n_jobs = 1
    autoencoder = MLPRegressor(
        hidden_layer_sizes=(16, 4, 16), activation="relu", batch_size=512,
        max_iter=120, random_state=args.seed,
    )
    clean = matrix[labels == 0]
    autoencoder.fit(clean, clean)
    bundle = {
        "source": args.source, "preprocessing": preprocessing, "random_forest": forest,
        "autoencoder": autoencoder, "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "feature_profile": profile, "version": uuid4().hex,
    }
    validation = groups["validation"]
    test = groups["test"]
    validation_scores = scores(bundle, validation)
    test_scores = scores(bundle, test)
    if args.source == "ecommerce":
        baseline = LogisticRegression(max_iter=300, class_weight="balanced")
        baseline.fit(matrix, labels)
        for subset, score_set in ((validation, validation_scores), (test, test_scores)):
            transformed = preprocessing.transform(features(subset, profile))
            score_set["logistic_regression"] = baseline.predict_proba(transformed)[:, 1]
    else:
        # Same split and sample as the main forest, with all balance information removed.
        limited_forest = clone(forest).set_params(n_jobs=args.workers)
        limited_forest.fit(paysim_amount_type(sampled), labels)
        for subset, score_set in ((validation, validation_scores), (test, test_scores)):
            score_set["random_forest_amount_type"] = limited_forest.predict_proba(
                paysim_amount_type(subset),
            )[:, 1]

    if args.compare:
        from xgboost import XGBClassifier

        boosted = XGBClassifier(
            n_estimators=100, max_depth=6, learning_rate=0.1, tree_method="hist",
            scale_pos_weight=(labels == 0).sum() / labels.sum(),
            random_state=args.seed, n_jobs=args.workers,
        ).fit(matrix, labels)
        isolation = IsolationForest(n_estimators=80, max_samples=512,
                                    random_state=args.seed, n_jobs=args.workers).fit(clean)
        for subset, score_set in ((validation, validation_scores), (test, test_scores)):
            transformed = preprocessing.transform(features(subset, profile))
            score_set["xgboost"] = boosted.predict_proba(transformed)[:, 1]
            score_set["isolation_forest"] = -isolation.score_samples(transformed)

    metrics = {}
    thresholds = {}
    for name, values in test_scores.items():
        threshold = choose_threshold(validation[label], validation_scores[name])
        thresholds[name] = threshold
        metrics[name] = {
            **evaluate(test[label], values >= threshold),
            "threshold": threshold,
            "average_precision": float(average_precision_score(test[label], values)),
        }
    if args.source == "paysim":
        metrics["full_drain_rule"] = evaluate(test[label], full_drain_rule(test))
    else:
        metrics["device_reuse_rule"] = evaluate(test[label], test["device_previous_purchases"] > 0)
    bundle["thresholds"] = thresholds

    report = {
        "dataset": args.source, "seed": args.seed, "split": boundaries,
        "feature_profile": profile, "model_version": bundle["version"],
        "counts": {
            name: {"transactions": len(rows), "fraud": int(rows[label].sum())}
            for name, rows in groups.items()
        },
        "fit_counts": {"normal": int((labels == 0).sum()), "fraud": int(labels.sum())},
        "threshold_selection": "Maximum fraud F1 on validation",
        "autoencoder_iterations": autoencoder.n_iter_,
        "sklearn_version": sklearn.__version__,
        "numpy_version": np.__version__,
        "metrics": metrics,
    }
    if args.source == "ecommerce":
        report["random_forest_high_recall"] = ecommerce_high_recall(
            validation[label], validation_scores["random_forest"], test[label], test_scores["random_forest"],
        )
    if args.mlflow_uri:
        import mlflow

        mlflow.set_tracking_uri(args.mlflow_uri)
        mlflow.set_experiment(f"fraud-streaming-{args.source}")
        with mlflow.start_run(run_name=bundle["version"]) as run:
            mlflow.log_params({"dataset": args.source, "feature_profile": profile, "seed": args.seed,
                               **boundaries})
            mlflow.log_metrics({f"{model}.{name}": value for model, values in metrics.items()
                                for name, value in values.items()})
            report["mlflow_run_id"] = run.info.run_id
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output_dir, suffix=".joblib", delete=False) as temporary:
        temporary_path = Path(temporary.name)
    try:
        joblib.dump(bundle, temporary_path, compress=3)
        archive = args.output_dir / "model_versions" / args.source
        archive.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=archive, suffix=".joblib", delete=False) as archive_file:
            archive_path = Path(archive_file.name)
        try:
            copyfile(temporary_path, archive_path)
            os.replace(archive_path, archive / f"{bundle['version']}.joblib")
        finally:
            archive_path.unlink(missing_ok=True)
        os.replace(temporary_path, args.output_dir / f"{args.source}.joblib")
    finally:
        temporary_path.unlink(missing_ok=True)
    result = json.dumps(report, indent=2)
    (args.output_dir / f"{args.source}_metrics.json").write_text(result + "\n", encoding="utf-8")
    print(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=CATEGORICAL)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments"))
    parser.add_argument("--train-end-step", type=int, default=480)
    parser.add_argument("--validation-end-step", type=int, default=600)
    parser.add_argument("--max-train-normal", type=int, default=120_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compare", action="store_true", help="Include XGBoost and Isolation Forest.")
    parser.add_argument("--mlflow-uri", help="Record evaluated metrics before publishing the new bundle.")
    args = parser.parse_args()
    if not 0 < args.train_end_step < args.validation_end_step:
        parser.error("Require 0 < train-end-step < validation-end-step.")
    if args.max_train_normal <= 0 or args.workers <= 0:
        parser.error("max-train-normal and workers must be positive.")
    train_and_evaluate(args)


if __name__ == "__main__":
    main()
