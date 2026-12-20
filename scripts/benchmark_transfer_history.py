"""Evaluate pre-transaction history for transfer fraud on SynSEPA and a separate replay."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from scripts.benchmark_fraud import evaluate, file_sha256


EVENT_FEATURES = ("amount", "hour", "day_of_week")
HISTORY_FEATURES = ("new_beneficiary", "sender_transfers_1h", "amount_to_sender_median_30d")
FPR_BUDGET = 0.003
SEED = 42
TRAIN_END = pd.Timestamp("2024-09-01")
VALIDATION_END = pd.Timestamp("2024-11-01")
TRANSFER_BEHAVIORS = ("routine", "new_beneficiary", "burst", "large_amount")
NORMAL_BEHAVIOR_WEIGHTS = (0.84, 0.08, 0.05, 0.03)
FRAUD_BEHAVIOR_WEIGHTS = (0.15, 0.40, 0.20, 0.25)


def transfer_features(rows):
    """Build features from the current event and strictly earlier sender events."""
    ordered = rows[["sender", "beneficiary", "timestamp", "amount"]].sort_values(
        ["sender", "timestamp"], kind="stable",
    )
    sender = ordered.groupby("sender", sort=False)
    first_beneficiary_use = ordered.groupby(["sender", "beneficiary"], sort=False)["timestamp"].transform("min")

    # All events with the same timestamp use the window of the first such event.
    # In particular, a missing first window must stay missing for every event in the tie.
    position = pd.Series(np.arange(len(ordered)), index=ordered.index)
    first_at_time = position.mask(ordered.duplicated(["sender", "timestamp"])).ffill().to_numpy(dtype=np.int64)
    count_1h = sender.rolling("1h", on="timestamp", closed="left")["amount"].count().to_numpy()[first_at_time]
    median_30d = sender.rolling("30D", on="timestamp", closed="left")["amount"].median().to_numpy()[first_at_time]

    frame = ordered[["amount"]].copy()
    frame["hour"] = ordered["timestamp"].dt.hour
    frame["day_of_week"] = ordered["timestamp"].dt.dayofweek
    frame["new_beneficiary"] = ordered["timestamp"].eq(first_beneficiary_use).astype(np.int8)
    frame["sender_transfers_1h"] = np.nan_to_num(count_1h, nan=0.0).astype(np.int32)
    frame["amount_to_sender_median_30d"] = ordered["amount"].div(np.where(median_30d > 0, median_30d, np.nan))
    return frame.reindex(rows.index)


def simulate_transfers(seed=SEED):
    """Create 500 transfers labelled fraud and 49,500 normal transfers with repeat senders."""
    rng = np.random.default_rng(seed)
    account_count, transfers_per_account = 500, 100
    fraud_positions = rng.integers(30, transfers_per_account, size=account_count)
    fraud_rows = np.arange(account_count) * transfers_per_account + fraud_positions
    normal_rows = np.setdiff1d(np.arange(account_count * transfers_per_account), fraud_rows)
    legitimate_full_drain = set(rng.choice(normal_rows, size=200, replace=False))
    full_drain_fraud = set(rng.choice(account_count, size=250, replace=False))
    epoch = pd.Timestamp("2025-01-01")
    transactions = []

    for account, fraud_position in enumerate(fraud_positions):
        timestamp = epoch + pd.Timedelta(seconds=int(rng.integers(0, 7 * 86400)))
        typical_amount = rng.lognormal(np.log(85), 0.8)
        recipient_count = int(rng.integers(4, 12))
        for position in range(transfers_per_account):
            event = account * transfers_per_account + position
            fraud = position == fraud_position
            weights = FRAUD_BEHAVIOR_WEIGHTS if fraud else NORMAL_BEHAVIOR_WEIGHTS
            behavior = rng.choice(TRANSFER_BEHAVIORS, p=weights)
            if behavior == "burst":
                gap = rng.integers(25, 1800)
            else:
                gap = rng.lognormal(np.log(12 * 3600), 0.9)
            timestamp += pd.Timedelta(seconds=max(1, int(gap)))
            if behavior == "new_beneficiary":
                beneficiary = f"new-{event}"
            else:
                beneficiary = f"usual-{account}-{rng.integers(recipient_count)}"
            amount = typical_amount * rng.lognormal(0, 0.55)
            if behavior == "large_amount":
                amount *= rng.uniform(3, 7)
            amount = max(0.01, round(amount, 2))

            full_drain = account in full_drain_fraud if fraud else event in legitimate_full_drain
            # Both labels share the same range for the partial-drain cases.
            fraction = 1.0 if full_drain else rng.uniform(0.50, 0.95)
            before = round(amount / fraction, 2)
            label = "fraud" if fraud else "legitimate"
            scenario = f"{label}_{'full_drain' if full_drain else 'partial_drain'}"
            transactions.append((f"SYN-{event:05d}", f"sender-{account}", beneficiary, timestamp,
                                 amount, before, round(before - amount, 2), int(fraud), scenario, behavior))

    rows = pd.DataFrame.from_records(transactions, columns=(
        "transaction_id", "sender", "beneficiary", "timestamp", "amount", "sender_balance_before",
        "sender_balance_after", "is_fraud", "scenario", "synthetic_behavior",
    ))
    return rows.sort_values("timestamp", kind="stable", ignore_index=True)


def threshold_at_fpr(labels, scores, budget=FPR_BUDGET):
    negatives = scores[np.asarray(labels) == 0]
    allowed = int(len(negatives) * budget)
    pivot = len(negatives) - allowed - 1
    # Scores tied at the cutoff all receive the same decision.
    return float(np.nextafter(np.partition(negatives, pivot)[pivot], np.inf))


def slice_metrics(rows, alerts, category):
    slices = {}
    for name, group in rows.assign(alert=alerts).groupby(category, sort=True):
        positives = group["is_fraud"].eq(1)
        true_alerts = int((group["alert"] & positives).sum())
        fraud = int(positives.sum())
        slices[name] = {
            "rows": len(group), "fraud": fraud, "true_alerts": true_alerts,
            "false_alerts": int((group["alert"] & ~positives).sum()),
            "recall": true_alerts / fraud if fraud else None,
        }
    return slices


def assess(rows, scores, threshold, categories=()):
    labels = rows["is_fraud"]
    alerts = scores >= threshold
    counts = evaluate(labels, alerts)
    return {
        "threshold": threshold, **counts, "fpr": counts["fp"] / (counts["fp"] + counts["tn"]),
        "slices": {category: slice_metrics(rows, alerts, category) for category in categories},
    }


def benchmark_dataset(rows, scores, validation_threshold, categories):
    matched_threshold = threshold_at_fpr(rows["is_fraud"], scores)
    return {
        "rows": len(rows), "fraud": int(rows["is_fraud"].sum()),
        "average_precision": float(average_precision_score(rows["is_fraud"], scores)),
        "validation_threshold": assess(rows, scores, validation_threshold, categories),
        "matched_fpr_on_evaluation": assess(rows, scores, matched_threshold, categories),
    }


def run(args):
    import catboost
    from catboost import CatBoostClassifier

    output = args.output
    filenames = {name: output / f"catboost_{name}.cbm" for name in ("event", "history")}
    replay_path = output / "synthetic_history_50000.csv"
    report_path = output / "benchmark.json"
    if any(path.exists() for path in (*filenames.values(), replay_path, report_path)):
        raise FileExistsError(f"Benchmark output already exists in {output}; select another --output directory")

    synsepa = pd.read_parquet(args.input, columns=[
        "account_id", "beneficiary_iban", "timestamp", "amount", "is_fraud", "fraud_type", "country_type",
    ]).rename(columns={"account_id": "sender", "beneficiary_iban": "beneficiary"})
    synsepa["timestamp"] = pd.to_datetime(synsepa["timestamp"], errors="raise")
    synsepa["geography"] = np.where(synsepa["country_type"].eq("domestic"), "domestic", "cross_border")
    train = synsepa["timestamp"].lt(args.train_before)
    validation = synsepa["timestamp"].ge(args.train_before) & synsepa["timestamp"].lt(args.validation_before)
    test = synsepa["timestamp"].ge(args.validation_before)
    splits = {"train": train, "validation": validation, "test": test}
    counts = {}
    for name, mask in splits.items():
        fraud = synsepa.loc[mask & synsepa["is_fraud"].eq(1), "fraud_type"]
        counts[name] = {"rows": int(mask.sum()), "fraud": len(fraud), "fraud_types": fraud.value_counts().to_dict()}
    if any(not 0 < part["fraud"] < part["rows"] for part in counts.values()):
        raise ValueError("Every chronological partition must contain both fraud and legitimate transfers")
    print(f"Building time-ordered features for {len(synsepa):,} SynSEPA transfers", flush=True)
    features = transfer_features(synsepa)
    replay = simulate_transfers(args.seed)
    replay_features = transfer_features(replay)

    params = {"iterations": args.iterations, "depth": 6, "learning_rate": 0.08, "loss_function": "Logloss",
              "auto_class_weights": "Balanced", "random_seed": args.seed, "thread_count": args.workers,
              "allow_writing_files": False, "verbose": False}
    inputs = {"event": EVENT_FEATURES, "history": EVENT_FEATURES + HISTORY_FEATURES}
    models, metrics, replay_predictions = {}, {}, {}
    for name, columns in inputs.items():
        print(f"Fitting {name} model on {counts['train']['rows']:,} transfers", flush=True)
        model = CatBoostClassifier(**params)
        model.fit(features.loc[train, list(columns)], synsepa.loc[train, "is_fraud"])
        validation_scores = model.predict_proba(features.loc[validation, list(columns)])[:, 1]
        threshold = threshold_at_fpr(synsepa.loc[validation, "is_fraud"], validation_scores)
        test_scores = model.predict_proba(features.loc[test, list(columns)])[:, 1]
        synthetic_scores = model.predict_proba(replay_features.loc[:, list(columns)])[:, 1]
        metrics[name] = {
            "features": list(columns),
            "validation": assess(synsepa.loc[validation], validation_scores, threshold),
            "synsepa_test": benchmark_dataset(synsepa.loc[test], test_scores, threshold, ("fraud_type", "geography")),
            "synthetic_test": benchmark_dataset(replay, synthetic_scores, threshold, ("scenario", "synthetic_behavior")),
        }
        models[name] = model
        replay_predictions[f"{name}_score"] = synthetic_scores
        replay_predictions[f"{name}_alert_validation_threshold"] = synthetic_scores >= threshold
        matched = metrics[name]["synthetic_test"]["matched_fpr_on_evaluation"]["threshold"]
        replay_predictions[f"{name}_alert_matched_fpr"] = synthetic_scores >= matched

    output.mkdir(parents=True, exist_ok=True)
    for name, model in models.items():
        model.save_model(str(filenames[name]))
    replay.join(replay_features[list(HISTORY_FEATURES)]).assign(**replay_predictions).to_csv(replay_path, index=False)
    digest = file_sha256(args.input)
    report = {
        "data": {"source": "https://huggingface.co/datasets/EpiphanyTech/SynSEPA", "sha256": digest},
        "split": {"train_before": args.train_before.isoformat(), "validation_before": args.validation_before.isoformat(),
                  "counts": counts},
        "fpr_budget": FPR_BUDGET, "catboost_version": catboost.__version__, "parameters": params,
        "synthetic_design": {"senders": 500, "transactions_per_sender": 100, "fraud": 500,
                             "behaviors": TRANSFER_BEHAVIORS, "normal_weights": NORMAL_BEHAVIOR_WEIGHTS,
                             "fraud_weights": FRAUD_BEHAVIOR_WEIGHTS},
        "metrics": metrics,
    }
    with report_path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Wrote benchmark to {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/external/synsepa_transactions.parquet"))
    parser.add_argument("--output", type=Path, default=Path("data/experiments/transfer_history"))
    parser.add_argument("--iterations", type=int, default=250)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--train-before", type=pd.Timestamp, default=TRAIN_END)
    parser.add_argument("--validation-before", type=pd.Timestamp, default=VALIDATION_END)
    args = parser.parse_args()
    if args.iterations < 1 or args.workers < 1:
        parser.error("iterations and workers must be positive")
    if not args.train_before < args.validation_before:
        parser.error("train cutoff must precede the validation cutoff")
    run(args)


if __name__ == "__main__":
    main()
