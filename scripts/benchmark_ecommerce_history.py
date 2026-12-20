"""Compare CatBoost with and without past device and IP activity on Fraud Ecommerce."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import catboost
from catboost import CatBoostClassifier
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts.benchmark_fraud import choose_threshold, evaluate, load_splits
from scripts.fraud_features import CATEGORICAL, features

HISTORY_COLUMNS = (
    "device_purchases_1h", "device_purchases_24h", "device_seconds_since_previous",
    "ip_purchases_1h", "ip_purchases_24h", "ip_previous_purchases",
)
DAILY_REVIEW_BUDGET = 100
MODEL_FILES = {"catboost_base": "ecommerce_catboost_base.cbm", "catboost_history": "ecommerce_history.cbm"}


def review_metrics(rows, label, scores):
    ranked = pd.DataFrame({"date": rows["purchase_time"].dt.normalize(), "label": rows[label],
                           "score": scores}).sort_values("score", ascending=False, kind="stable")
    reviewed = ranked.groupby("date", sort=False).head(DAILY_REVIEW_BUDGET)
    caught = int(reviewed["label"].sum())
    return {
        "reviewed": len(reviewed), "review_true_positives": caught,
        "review_precision": caught / len(reviewed), "review_recall": caught / int(rows[label].sum()),
    }


def train(args):
    groups, label, split = load_splits("ecommerce", args.input, 480, 600, include_temporal_history=True)
    models = {}
    results = {}
    frames = {name: features(rows, "ecommerce") for name, rows in groups.items()}
    parameters = {"iterations": 350, "depth": 6, "learning_rate": .08, "auto_class_weights": "Balanced",
                  "random_seed": args.seed, "thread_count": args.workers, "allow_writing_files": False}
    for name, extra in (("catboost_base", ()), ("catboost_history", HISTORY_COLUMNS)):
        inputs = {part: frame.join(groups[part][list(extra)]) if extra else frame for part, frame in frames.items()}
        model = CatBoostClassifier(**parameters, cat_features=list(CATEGORICAL["ecommerce"]), verbose=False)
        model.fit(inputs["train"], groups["train"][label])
        validation_scores = model.predict_proba(inputs["validation"])[:, 1]
        threshold = choose_threshold(groups["validation"][label], validation_scores)
        predictions = model.predict_proba(inputs["test"])[:, 1]
        truth = groups["test"][label]
        results[name] = {
            **evaluate(truth, predictions >= threshold), "threshold": threshold,
            "average_precision": float(average_precision_score(truth, predictions)),
            **review_metrics(groups["test"], label, predictions),
        }
        models[name] = model

    candidate = models["catboost_history"]
    report = {
        "dataset": "ecommerce", "data_sha256": sha256(args.input.read_bytes()).hexdigest(), "split": split,
        "counts": {name: {"transactions": len(rows), "fraud": int(rows[label].sum())}
                   for name, rows in groups.items()},
        "model_parameters": parameters, "catboost_version": catboost.__version__,
        "threshold_selection": "Maximum fraud F1 on validation", "daily_review_budget": DAILY_REVIEW_BUDGET,
        "metrics": results, "model_files": MODEL_FILES,
        "history_feature_importance": {name: float(value) for name, value in
                                       zip(candidate.feature_names_, candidate.get_feature_importance())},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model.save_model(str(args.output_dir / MODEL_FILES[name]))
    output = json.dumps(report, indent=2)
    (args.output_dir / "ecommerce_history.json").write_text(output + "\n", encoding="utf-8")
    print(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/Fraud_Data.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/experiments"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive.")
    train(args)


if __name__ == "__main__":
    main()
