"""Evaluate the deployed fraud model on labeled CSV rows at its saved threshold."""

import argparse
from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import average_precision_score

from scripts.benchmark_fraud import evaluate
from scripts.ecommerce_checkout import CHECKOUT_SOURCE, checkout_events, checkout_scores, utc_timestamp
from scripts.ecommerce_data import ecommerce_events
from scripts.fraud_features import FEATURE_INPUTS, PAYSIM_TYPES, paysim_lightgbm_features, scores


def evaluation_data(source, input_path, model_dir, bundle):
    if source == "synthetic":
        return input_path or Path("data/synthetic_fraud.csv"), None

    if source == CHECKOUT_SOURCE:
        report = bundle["evaluation"]
        default_input = Path("data/external") / Path(report["dataset"]).name
        cutoff = report["train_until"]
    else:
        report_path = model_dir / f"{source}_metrics.json"
        report = json.loads(report_path.read_text(encoding="utf-8"))
        default_input = Path("data/paysim.csv" if source == "paysim" else "data/Fraud_Data.csv")
        cutoff = report["split"]["validation_end_inclusive"]
    if report["model_version"] != bundle["version"]:
        raise ValueError("The evaluation report and model bundle must have the same version.")
    return input_path or default_input, cutoff


def load_rows(source, path, cutoff, model_source, bundle):
    if source == CHECKOUT_SOURCE:
        end = utc_timestamp(cutoff)
        return pd.DataFrame.from_records(
            event for event in checkout_events(path, min_purchase_time=end)
            if datetime.fromisoformat(event["transaction_time"]) > end
        )
    if source == "ecommerce":
        end = datetime.fromisoformat(cutoff)
        return pd.DataFrame.from_records(
            event for event in ecommerce_events(path) if event["purchase_time"] > end
        )

    profile = bundle.get("feature_profile", model_source)
    columns = [*FEATURE_INPUTS[profile], "isFraud"]
    if source == "synthetic":
        return pd.read_csv(path, usecols=columns, float_precision="round_trip")

    end_step = int(cutoff)
    with pd.read_csv(path, usecols=[*columns, "step"], chunksize=100_000,
                     float_precision="round_trip") as chunks:
        return pd.concat([
            chunk.loc[chunk["step"].gt(end_step) & chunk["type"].isin(PAYSIM_TYPES)]
            for chunk in chunks
        ], ignore_index=True)


def benchmark(source, input_path, model_dir, sample_size, seed):
    model_source = "paysim" if source == "synthetic" else source
    bundle = joblib.load(model_dir / f"{model_source}.joblib")
    if bundle["source"] != model_source:
        raise ValueError(f"The model bundle must declare source {model_source}.")
    paysim_lightgbm = model_source == "paysim" and bundle.get("model_kind") == "paysim_lightgbm"
    if model_source != CHECKOUT_SOURCE and not paysim_lightgbm and bundle["sklearn_version"] != sklearn.__version__:
        raise ValueError(f"Use scikit-learn {bundle['sklearn_version']} or the consumer container.")

    path, cutoff = evaluation_data(source, input_path, model_dir, bundle)
    rows = load_rows(source, path, cutoff, model_source, bundle)
    if len(rows) < sample_size:
        raise ValueError(f"{path} has {len(rows):,} eligible rows. Request at most that many with --rows.")
    sample = rows.sample(n=sample_size, random_state=seed)
    labels = sample.pop("isFraud")
    if set(labels.unique()) != {0, 1}:
        raise ValueError("The sample must have binary labels and include both normal and fraud rows.")

    if model_source != CHECKOUT_SOURCE:
        required = list(FEATURE_INPUTS[bundle.get("feature_profile", model_source)])
        if sample[required].isna().any().any():
            raise ValueError("The sample has rows with missing model inputs.")

    if model_source == CHECKOUT_SOURCE:
        name = "lightgbm"
        threshold = bundle["threshold"]
        probabilities = checkout_scores(bundle, sample)
    elif paysim_lightgbm:
        from lightgbm import Booster

        name = "lightgbm"
        threshold = bundle["threshold"]
        booster = Booster(model_str=bundle["model_text"])
        probabilities = booster.predict(paysim_lightgbm_features(sample), num_threads=1, validate_features=True)
    else:
        name = "random_forest"
        threshold = bundle["thresholds"][name]
        probabilities = scores(bundle, sample)[name]

    if not np.isfinite(probabilities).all():
        raise ValueError("The model returned non-finite scores.")
    metrics = evaluate(labels, probabilities >= threshold)
    fraud_rows = metrics["tp"] + metrics["fn"]
    normal_rows = metrics["tn"] + metrics["fp"]
    specificity = metrics["tn"] / normal_rows
    return {
        "source": source,
        "input": str(path),
        "holdout_after": cutoff,
        "available_rows": len(rows),
        "sample_rows": sample_size,
        "seed": seed,
        "fraud_rows": fraud_rows,
        "fraud_rate": fraud_rows / sample_size,
        "model": name,
        "model_version": bundle["version"],
        "threshold": float(threshold),
        "metrics": {
            **metrics,
            "accuracy": (metrics["tp"] + metrics["tn"]) / sample_size,
            "always_normal_accuracy": normal_rows / sample_size,
            "balanced_accuracy": (metrics["recall"] + specificity) / 2,
            "average_precision": float(average_precision_score(labels, probabilities)),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("paysim", "ecommerce", CHECKOUT_SOURCE, "synthetic"))
    parser.add_argument("--input", type=Path,
                        help="Labeled CSV in the selected source's schema. Include prior rows for Ecommerce history.")
    parser.add_argument("--model-dir", type=Path, default=Path("data/experiments"))
    parser.add_argument("--rows", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.rows < 2:
        parser.error("--rows must be at least 2.")
    try:
        report = benchmark(args.source, args.input, args.model_dir, args.rows, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
