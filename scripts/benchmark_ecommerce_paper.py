"""Adapt the published 80/20 Ecommerce benchmark to the project's available data."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder

from scripts.benchmark_ecommerce_feedback import lookup_country, performance, target_points
from scripts.benchmark_ecommerce_target import CHECKOUT_FIELDS, load_ecommerce
from scripts.benchmark_fraud import file_sha256
from scripts.ecommerce_checkout import CHECKOUT_CATEGORICAL, checkout_estimators, checkout_features


PAPER = "https://nghiencuu.tapchikinhtetaichinh.vn/ung-dung-mo-hinh-hoc-may-trong-phat-hien-va-ngan-chan-gian-lan-giao-dich-thuong-mai-dien-tu-nghien-cuu-thuc-nghiem-tren-tap-du-lieu-lon-173654.html"
SEED = 42
THRESHOLD = 0.5
PAPER_PRECISION, PAPER_RECALL, PAPER_ACCURACY = 0.964, 0.966, 0.972


def prepare_features(input_path, ip_country):
    if "is_fraud" in pd.read_csv(input_path, nrows=0):
        rows = pd.read_csv(input_path)
        rows["purchase_time"] = pd.to_datetime(rows["transaction_time"], utc=True, errors="raise")
        rows["class"] = rows["is_fraud"]
        return rows, checkout_features(rows), list(CHECKOUT_CATEGORICAL)
    rows, basic, history = load_ecommerce(input_path)
    checkout = [name for name in CHECKOUT_FIELDS if name in history]
    matrix = pd.DataFrame({
        "amount": rows["purchase_value"], "purchase_hour": history["purchase_hour"],
        "purchase_day": history["purchase_day"],
        "account_age_days": (rows["purchase_time"] - rows["signup_time"]).dt.total_seconds().div(86400),
        "device_previous_purchases": np.expm1(basic["device_previous_purchases"]),
        "amount_to_device_mean_30d": history["device_amount_to_mean_30d"],
        "traffic_source": basic["traffic_source"], "browser": basic["browser"],
    }).join(history[checkout])
    categorical = ["traffic_source", "browser", *checkout]
    if ip_country:
        matrix["ip_country"] = lookup_country(rows["ip_address"], pd.read_csv(ip_country))
        categorical.append("ip_country")
    return rows, matrix, categorical


def splits(rows, labels):
    indexes = np.arange(len(rows))
    time = rows["purchase_time"]
    train_until = time.sort_values(kind="stable").iloc[int(len(rows) * 0.80) - 1]
    before = time.le(train_until).to_numpy()
    random_train, random_test = train_test_split(indexes, test_size=0.20, random_state=SEED, stratify=labels)
    return {"chronological": (indexes[before], indexes[~before]),
            "stratified_random": (random_train, random_test)}


def run(args):
    import lightgbm

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    rows, matrix, categorical = prepare_features(args.input, args.ip_country)
    labels = rows["class"].to_numpy()
    first_second = ((rows["purchase_time"] - rows["signup_time"]).dt.total_seconds().between(0, 1).to_numpy()
                    if "signup_time" in rows else None)
    numeric = [name for name in matrix.columns if name not in categorical]
    result = {}
    for method, (train, test) in splits(rows, labels).items():
        if set(labels[train]) != {0, 1} or set(labels[test]) != {0, 1}:
            raise ValueError(f"Both partitions need both labels for {method}")
        preprocessor = ColumnTransformer([
            ("numeric", SimpleImputer(strategy="median", keep_empty_features=True), numeric),
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical),
        ], sparse_threshold=1.0)
        training = preprocessor.fit_transform(matrix.iloc[train])
        testing = preprocessor.transform(matrix.iloc[test])
        truth = labels[test]
        metrics = {}
        for name, model in checkout_estimators(args.workers, SEED).items():
            print(f"Training {name} for {method} ({len(train):,}/{len(test):,} rows)", flush=True)
            model.fit(training, labels[train])
            scores = (model.booster_.predict(testing, num_threads=args.workers) if name == "lightgbm"
                      else model.predict_proba(testing)[:, 1])
            threshold_metrics = performance(truth, scores, THRESHOLD)
            diagnostic = target_points(truth, scores)
            published = {"precision_target": PAPER_PRECISION, "recall_target": PAPER_RECALL}
            paper_points = target_points(truth, scores, **published)
            metrics[name] = {
                "at_0_5": {**threshold_metrics, "accuracy": (threshold_metrics["tp"] + threshold_metrics["tn"]) / len(test)},
                "average_precision": float(average_precision_score(truth, scores)),
                "precision_95_89_diagnostic": performance(truth, scores, diagnostic["precision_target"]),
                "recall_70_diagnostic": performance(truth, scores, diagnostic["recall_target"]),
                "both_targets_feasible_diagnostic": diagnostic["jointly_feasible"],
                "paper_targets": {
                    "both_feasible_diagnostic": paper_points["jointly_feasible"],
                    "at_target_precision": performance(truth, scores, paper_points["precision_target"], **published),
                    "at_target_recall": performance(truth, scores, paper_points["recall_target"], **published),
                },
                "parameters": model.get_params(),
            }
        errors_per_fraud = 1 - PAPER_RECALL + PAPER_RECALL * (1 / PAPER_PRECISION - 1)
        result[method] = {
            "train_rows": len(train), "train_fraud": int(labels[train].sum()),
            "test_rows": len(test), "test_fraud": int(truth.sum()),
            "max_train_time": rows.iloc[train]["purchase_time"].max().isoformat(),
            "min_test_time": rows.iloc[test]["purchase_time"].min().isoformat(),
            "paper_accuracy_implied_by_binary_precision_recall": float(1 - truth.mean() * errors_per_fraud),
            "purchase_within_one_second_of_signup": {
                period: {"fraud": int(np.sum(first_second[subset] & (labels[subset] == 1))),
                         "legitimate": int(np.sum(first_second[subset] & (labels[subset] == 0)))}
                for period, subset in (("train", train), ("test", test))
            } if first_second is not None else None,
            "metrics": metrics,
        }
    digest = file_sha256(args.input)
    report = {
        "paper": PAPER, "dataset": str(args.input), "data_sha256": digest, "seed": SEED,
        "lightgbm_version": lightgbm.__version__, "features": list(matrix.columns),
        "paper_reported_lightgbm": {"accuracy": PAPER_ACCURACY, "precision": PAPER_PRECISION, "recall": PAPER_RECALL},
        "differences": {"article_input": "Trans100K.xlsx", "historical_spend_proxy": (
                            None if "is_fraud" in rows else "device rolling mean over 30 days"),
                        "test_threshold_assumption": THRESHOLD, "ip_country_source": str(args.ip_country) if args.ip_country else None},
        "splits": result,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Wrote {args.output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/Fraud_Data.csv"))
    parser.add_argument("--ip-country", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data/experiments/ecommerce_paper_benchmark.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
