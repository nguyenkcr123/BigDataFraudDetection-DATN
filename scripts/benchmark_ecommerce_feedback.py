"""Measure checkout geography and prior confirmed fraud at a constrained alert budget."""

import argparse
import json
from math import ceil, floor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from scripts.benchmark_ecommerce_target import CHECKOUT_FIELDS, load_ecommerce
from scripts.benchmark_fraud import evaluate, file_sha256
from scripts.benchmark_transfer_history import threshold_at_fpr
from scripts.fraud_features import CATEGORICAL


TARGET_PRECISION = 0.9589
TARGET_RECALL = 0.70
FPR_BUDGET = 31 / 21633


def lookup_country(addresses, ranges):
    ranges = ranges.sort_values("lower_bound_ip_address")
    lower = ranges["lower_bound_ip_address"].to_numpy(dtype=float)
    upper = ranges["upper_bound_ip_address"].to_numpy(dtype=float)
    if not len(lower) or np.any(upper < lower) or np.any(lower[1:] <= upper[:-1]):
        raise ValueError("IP range table must contain non-overlapping intervals")
    # Country lookup uses integer network ranges. Exact fractional IP tokens
    # are still retained separately when matching earlier transactions.
    address = np.floor(pd.to_numeric(addresses, errors="coerce").to_numpy(dtype=float, na_value=np.nan))
    position = np.searchsorted(lower, address, side="right") - 1
    valid = (position >= 0) & np.isfinite(address) & (address <= upper[np.clip(position, 0, len(upper) - 1)])
    country = np.full(len(address), "unknown", dtype=object)
    country[valid] = ranges["country"].fillna("unknown").to_numpy()[position[valid]]
    return country


def known_history(keys, query_time, report_time, labels, sources, name):
    count = np.zeros(len(keys), dtype=np.int32)
    fraud = np.zeros(len(keys), dtype=np.int32)
    for indexes in keys.groupby(keys, sort=False).indices.values():
        released = indexes[sources[indexes]]
        if not len(released):
            continue
        ordered = released[np.argsort(report_time[released], kind="stable")]
        # A label arriving at the exact moment of scoring is not visible yet.
        seen = np.searchsorted(report_time[ordered], query_time[indexes], side="left")
        count[indexes] = seen
        fraud[indexes] = np.r_[0, np.cumsum(labels[ordered])][seen]
    return {f"{name}_known_outcomes": count, f"{name}_known_fraud": fraud}


def target_points(truth, scores, *, precision_target=TARGET_PRECISION, recall_target=TARGET_RECALL):
    precision, recall, thresholds = precision_recall_curve(truth, scores)
    precision, recall = precision[:-1], recall[:-1]
    high_precision = np.flatnonzero((precision >= precision_target) & (recall > 0))
    high_recall = np.flatnonzero(recall >= recall_target)
    return {
        "precision_target": thresholds[high_precision[np.argmax(recall[high_precision])]] if len(high_precision) else None,
        "recall_target": thresholds[high_recall[np.argmax(precision[high_recall])]],
        "jointly_feasible": bool(np.any((precision >= precision_target) & (recall >= recall_target))),
    }


def performance(truth, scores, cutoff, *, precision_target=TARGET_PRECISION, recall_target=TARGET_RECALL):
    if cutoff is None:
        return None
    result = evaluate(truth, scores >= cutoff)
    return {**result, "threshold": float(cutoff), "meets_target": (
        result["precision"] >= precision_target and result["recall"] >= recall_target
    )}


def assess(labels, scores):
    valid, test = labels["validation"], labels["test"]
    valid_scores, test_scores = scores["validation"], scores["test"]
    validation = target_points(valid, valid_scores)
    diagnostic = target_points(test, test_scores)
    budget = threshold_at_fpr(valid, valid_scores, FPR_BUDGET)
    test_budget = threshold_at_fpr(test, test_scores, FPR_BUDGET)
    return {
        "validation_budget": performance(valid, valid_scores, budget),
        "test_at_validation_budget": performance(test, test_scores, budget),
        "test_at_validation_precision_target": performance(test, test_scores, validation["precision_target"]),
        "test_average_precision": float(average_precision_score(test, test_scores)),
        "test_diagnostic": {
            "budget": performance(test, test_scores, test_budget),
            "precision_target": performance(test, test_scores, diagnostic["precision_target"]),
            "recall_target": performance(test, test_scores, diagnostic["recall_target"]),
            "jointly_feasible": diagnostic["jointly_feasible"],
        },
    }


def run(args):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping

    if args.output.exists():
        raise FileExistsError(f"Report already exists at {args.output}")
    rows, _, context = load_ecommerce(args.input)
    timestamp = rows["purchase_time"]
    first = timestamp.iloc[int(len(rows) * 0.70) - 1]
    second = timestamp.iloc[int(len(rows) * 0.85) - 1]
    original_train = timestamp.le(first)
    evaluation = {"validation": timestamp.gt(first) & timestamp.le(second), "test": timestamp.gt(second)}
    if args.feedback_delay_days is not None:
        known_at = timestamp + pd.Timedelta(days=args.feedback_delay_days)
        feedback_policy = {"mode": "simulated_delay", "days": args.feedback_delay_days}
    else:
        known_at = pd.to_datetime(rows["fraud_label_available_at"], errors="raise", utc=True)
        feedback_policy = {"mode": "recorded_availability"}
    if known_at.lt(timestamp).any():
        raise ValueError("Fraud labels cannot be confirmed before the transaction")
    eligible = original_train & known_at.notna()
    train = eligible & known_at.le(first)
    labels = {name: rows.loc[part, "class"].to_numpy() for name, part in {"train": train, **evaluation}.items()}
    if any(set(np.unique(group)) != {0, 1} for group in labels.values()):
        raise ValueError("Mature training, validation and test must each contain both classes")

    time = timestamp.array.as_unit("ns").asi8
    report_time = known_at.array.as_unit("ns").asi8
    raw_labels = rows["class"].to_numpy(dtype=np.int8)
    device = rows["device_id"].replace("", pd.NA)
    ip = rows["ip_address"].replace("", pd.NA)
    keys = {"device": device, "ip": ip, "device_ip": device.str.cat(ip, sep="/"), "user": rows["user_id"]}
    if "card_token" in rows:
        keys["card"] = rows["card_token"].replace("", pd.NA)
    sources = eligible.to_numpy()
    feedback = {}
    for name, identity in keys.items():
        feedback.update(known_history(identity, time, report_time, raw_labels, sources, name))

    country = None
    if args.ip_country:
        country = lookup_country(ip, pd.read_csv(args.ip_country))
    enriched = context.assign(ip_country=country) if country is not None else context
    fields = {"context": context}
    if country is not None:
        fields["context_country"] = enriched
    fields["context_confirmed_fraud"] = enriched.assign(**feedback)
    results = {}
    for name, matrix in fields.items():
        categories = [*CATEGORICAL["ecommerce"], *(col for col in (*CHECKOUT_FIELDS, "ip_country") if col in matrix)]
        catboost = CatBoostClassifier(iterations=400, depth=5, learning_rate=0.07, random_seed=42,
                                     cat_features=categories, thread_count=args.workers,
                                     allow_writing_files=False, auto_class_weights="Balanced", verbose=False)
        model_name = f"catboost_{name}"
        print(f"Training {model_name} on {int(train.sum()):,} mature transactions", flush=True)
        catboost.fit(matrix.loc[train], labels["train"])
        ranked = {key: catboost.predict_proba(matrix.loc[part], thread_count=args.workers)[:, 1]
                  for key, part in evaluation.items()}
        results[model_name] = assess(labels, ranked)

        lgb_inputs = matrix.copy()
        for col in categories:
            lgb_inputs[col] = pd.Categorical(lgb_inputs[col], categories=pd.Index(lgb_inputs.loc[train, col].unique()))
        lightgbm = LGBMClassifier(n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=80,
                                  reg_lambda=2.0, n_jobs=args.workers, random_state=42, metric="average_precision",
                                  deterministic=True, force_col_wise=True, verbosity=-1)
        model_name = f"lightgbm_{name}"
        print(f"Training {model_name}", flush=True)
        lightgbm.fit(lgb_inputs.loc[train], labels["train"], categorical_feature=categories,
                     eval_set=[(lgb_inputs.loc[evaluation["validation"]], labels["validation"])],
                     callbacks=[early_stopping(35, verbose=False)])
        ranked = {key: lightgbm.predict_proba(lgb_inputs.loc[part])[:, 1] for key, part in evaluation.items()}
        results[model_name] = assess(labels, ranked)

    coverage = {}
    for name in keys:
        related = feedback[f"{name}_known_fraud"] > 0
        coverage[name] = {split: evaluate(labels[split], related[part.to_numpy()])
                          for split, part in evaluation.items()}
    test_goal = ceil(TARGET_RECALL * int(labels["test"].sum()))
    digest = file_sha256(args.input)
    report = {
        "data_sha256": digest, "train_end": first.isoformat(), "validation_end": second.isoformat(),
        "feedback": feedback_policy, "feedback_source": "training transactions only",
        "coverage_of_known_fraud_links": coverage,
        "country": {"ranges_used": str(args.ip_country) if args.ip_country else None,
                    "matched_transactions": int(np.count_nonzero(country != "unknown")) if country is not None else 0},
        "targets": {"precision": TARGET_PRECISION, "recall": TARGET_RECALL, "test_fraud_needed": test_goal,
                    "allowed_false_alerts_at_min_fraud": floor(test_goal * (1 / TARGET_PRECISION - 1)),
                    "validation_fpr_budget": FPR_BUDGET},
        "counts": {name: {"rows": len(y), "fraud": int(y.sum())} for name, y in labels.items()},
        "models": results,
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
    parser.add_argument("--feedback-delay-days", type=int,
                        help="Simulate label availability when no fraud_label_available_at column is supplied")
    parser.add_argument("--output", type=Path, default=Path("data/experiments/ecommerce_feedback_target.json"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.feedback_delay_days is not None and args.feedback_delay_days < 1:
        parser.error("feedback delay must be positive")
    if args.feedback_delay_days is None and "fraud_label_available_at" not in pd.read_csv(args.input, nrows=0):
        parser.error("provide fraud_label_available_at in the CSV or set an explicit feedback delay for a simulation")
    if args.workers < 1:
        parser.error("workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
