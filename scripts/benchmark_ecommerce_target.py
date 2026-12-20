"""Benchmark Ecommerce fraud detection against an explicit false-alert budget."""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from scripts.benchmark_fraud import evaluate, file_sha256
from scripts.benchmark_transfer_history import threshold_at_fpr
from scripts.fraud_features import CATEGORICAL, features


TARGET_PRECISION = 0.964
TARGET_RECALL = 0.966
SCREEN_RECALL = 0.99
FALSE_POSITIVE_BUDGET = 37 / 21633
WINDOWS = {"1h": pd.Timedelta(hours=1).value, "24h": pd.Timedelta(days=1).value,
           "30d": pd.Timedelta(days=30).value}
CHECKOUT_FIELDS = ("avs_result", "cvv_result", "three_ds_result", "billing_shipping_match")


def prior_activity(keys, times, amounts, prefix):
    """Keys can repeat. Times are chronological, and equal timestamps share a window."""
    count = np.zeros(len(keys), dtype=np.int32)
    counts = {window: np.zeros(len(keys), dtype=np.int32) for window in ("1h", "24h")}
    elapsed = np.full(len(keys), np.nan)
    amount_ratio = np.full(len(keys), np.nan)
    for positions in keys.groupby(keys, sort=False).indices.values():
        if len(positions) < 2:
            continue
        when = times[positions]
        value = amounts[positions]
        end = np.searchsorted(when, when, side="left")
        count[positions] = end
        has_previous = end > 0
        elapsed[positions[has_previous]] = (when[has_previous] - when[end[has_previous] - 1]) / 1e9
        for window in counts:
            start = np.searchsorted(when, when - WINDOWS[window], side="left")
            counts[window][positions] = end - start
        start = np.searchsorted(when, when - WINDOWS["30d"], side="left")
        sums = np.r_[0.0, np.cumsum(value)]
        prior_total = sums[end] - sums[start]
        amount_ratio[positions] = np.divide(value * (end - start), prior_total,
                                            out=np.full(len(end), np.nan), where=prior_total > 0)
    return {
        f"{prefix}_previous_purchases": count, f"{prefix}_purchases_1h": counts["1h"],
        f"{prefix}_purchases_24h": counts["24h"], f"{prefix}_seconds_since_previous": elapsed,
        f"{prefix}_amount_to_mean_30d": amount_ratio,
    }


def load_ecommerce(path):
    rows = pd.read_csv(path, dtype={"user_id": "string", "transaction_id": "string", "card_token": "string",
                                    "device_id": "string", "ip_address": "string"})
    rows["purchase_time"] = pd.to_datetime(rows["purchase_time"], errors="raise", utc=True)
    rows["signup_time"] = pd.to_datetime(rows["signup_time"], errors="raise", utc=True)
    rows = rows.sort_values("purchase_time", kind="stable", ignore_index=True)
    key = "transaction_id" if "transaction_id" in rows else "user_id"
    rows["transaction_id"] = rows[key]
    if rows["transaction_id"].isna().any() or not rows["transaction_id"].is_unique:
        raise ValueError("A stable, unique transaction_id is required when user_id is repeated")
    times = rows["purchase_time"].array.as_unit("ns").asi8
    amounts = rows["purchase_value"].to_numpy(dtype=float)
    ip = rows["ip_address"].replace("", pd.NA)
    ip_number = pd.to_numeric(ip, errors="coerce")
    # The public dataset stores fractional IP tokens. Keep exact tokens for identity
    # history and use numeric range buckets as a separate, coarser signal.
    ip_bucket = ip_number.where(ip_number.between(0, 2**32 - 1)).floordiv(256).astype("Int64")
    device = rows["device_id"].replace("", pd.NA)
    identity = {"device": device, "ip": ip, "ip_bucket": ip_bucket,
                "device_ip": device.str.cat(ip, sep="/"), "user": rows["user_id"]}
    if "card_token" in rows:
        identity["card"] = rows["card_token"].replace("", pd.NA)
    history = {}
    for name, keys in identity.items():
        history.update(prior_activity(keys, times, amounts, name))
    basic = features(pd.DataFrame({
        "amount": amounts, "account_age_seconds": (rows["purchase_time"] - rows["signup_time"]).dt.total_seconds(),
        "device_previous_purchases": history.pop("device_previous_purchases"),
        "traffic_source": rows["source"], "browser": rows["browser"],
    }), "ecommerce")
    context = basic.assign(purchase_hour=rows["purchase_time"].dt.hour, purchase_day=rows["purchase_time"].dt.dayofweek,
                           signup_hour=rows["signup_time"].dt.hour, **history)
    checkout = [name for name in CHECKOUT_FIELDS if name in rows]
    if checkout:
        if "checkout_context_at" not in rows:
            raise ValueError("Checkout signals require the checkout_context_at timestamp")
        ready = pd.to_datetime(rows["checkout_context_at"], errors="raise", utc=True)
        observed = ready.le(rows["purchase_time"])
        for name in checkout:
            context[name] = rows[name].astype("string").where(observed).fillna("missing_checkout_signal").astype(object)
    return rows, basic, context


def verification_outcomes(rows, path):
    """Read recorded challenge outcomes for a delayed decision. Late results are unavailable."""
    verified = pd.read_csv(path, dtype={"transaction_id": "string", "verification_result": "string"})
    if verified["transaction_id"].isna().any() or not verified["transaction_id"].is_unique:
        raise ValueError("Verification input must have one row per transaction_id")
    if not verified["verification_result"].isin(("passed", "failed", "unavailable")).all():
        raise ValueError("verification_result must be passed, failed or unavailable")
    verified = rows[["transaction_id", "purchase_time"]].merge(verified, on="transaction_id", how="left",
                                                               validate="one_to_one")
    ready = pd.to_datetime(verified["verification_available_at"], errors="raise", utc=True)
    decision = pd.to_datetime(verified["decision_at"], errors="raise", utc=True)
    available = ready.ge(verified["purchase_time"]) & ready.le(decision)
    return verified["verification_result"].where(available).fillna("unavailable")


def select_screen_threshold(labels, scores):
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    choices = np.flatnonzero(recall[:-1] >= SCREEN_RECALL)
    return thresholds[choices[np.argmax(precision[choices])]]


def measure(labels, alerts):
    result = evaluate(labels, alerts)
    return {**result, "false_positive_rate": result["fp"] / (result["fp"] + result["tn"]),
            "attains_target": result["precision"] >= TARGET_PRECISION and result["recall"] >= TARGET_RECALL}


def run(args):
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier, early_stopping

    rows, basic, context = load_ecommerce(args.input)
    if args.output.exists():
        raise FileExistsError(f"Report already exists at {args.output}")
    timestamp = rows["purchase_time"]
    train_end = timestamp.iloc[int(len(rows) * 0.70) - 1]
    validation_end = timestamp.iloc[int(len(rows) * 0.85) - 1]
    train = timestamp.le(train_end)
    partitions = {"validation": timestamp.gt(train_end) & timestamp.le(validation_end),
                  "test": timestamp.gt(validation_end)}
    labels = {name: rows.loc[part, "class"].to_numpy() for name, part in {"train": train, **partitions}.items()}
    if any(set(np.unique(values)) != {0, 1} for values in labels.values()):
        raise ValueError("Train, validation and test must each contain both classes")
    categories = [*CATEGORICAL["ecommerce"], *(name for name in CHECKOUT_FIELDS if name in context)]
    scores = {}
    if args.input.resolve() == Path("data/Fraud_Data.csv").resolve():
        saved = CatBoostClassifier()
        saved.load_model(str(args.model_dir / "ecommerce_catboost_base.cbm"))
        scores["existing_catboost"] = {name: saved.predict_proba(basic.loc[part])[:, 1]
                                       for name, part in partitions.items()}
        forest = joblib.load(args.model_dir / "ecommerce.joblib")
        scores["existing_random_forest"] = {
            name: forest["random_forest"].predict_proba(forest["preprocessing"].transform(basic.loc[part]))[:, 1]
            for name, part in partitions.items()
        }

    boosted = CatBoostClassifier(iterations=450, depth=6, learning_rate=0.06, random_seed=42,
                                 cat_features=categories, thread_count=args.workers, allow_writing_files=False,
                                 auto_class_weights="Balanced", verbose=False)
    boosted.fit(context.loc[train], labels["train"])
    scores["catboost_history"] = {name: boosted.predict_proba(context.loc[part])[:, 1]
                                  for name, part in partitions.items()}

    for column in categories:
        context[column] = pd.Categorical(context[column], categories=pd.Index(context.loc[train, column].unique()))
    for leaves in (15, 31, 63):
        model = LGBMClassifier(n_estimators=450, learning_rate=0.05, num_leaves=leaves, min_child_samples=80,
                               reg_lambda=2, n_jobs=args.workers, random_state=42, metric="average_precision",
                               deterministic=True, force_col_wise=True, verbosity=-1)
        model.fit(context.loc[train], labels["train"], categorical_feature=categories,
                  eval_set=[(context.loc[partitions["validation"]], labels["validation"])],
                  callbacks=[early_stopping(35, verbose=False)])
        scores[f"lightgbm_history_{leaves}"] = {name: model.predict_proba(context.loc[part])[:, 1]
                                               for name, part in partitions.items()}

    screening = scores.get("existing_catboost", scores["catboost_history"])
    screen_threshold = select_screen_threshold(labels["validation"], screening["validation"])
    screen = {name: values >= screen_threshold for name, values in screening.items()}
    results = {}
    decisions = {}
    for name, ranked in scores.items():
        for gated in (False, True):
            if gated and not name.startswith(("catboost_history", "lightgbm_history")):
                continue
            candidate = f"screen_then_{name}" if gated else name
            evaluation = {part: np.where(screen[part], value, -np.inf) if gated else value
                          for part, value in ranked.items()}
            threshold = threshold_at_fpr(labels["validation"], evaluation["validation"], FALSE_POSITIVE_BUDGET)
            decisions[candidate] = {part: value >= threshold for part, value in evaluation.items()}
            results[candidate] = {
                "validation_threshold": threshold if np.isfinite(threshold) else None,
                "validation": measure(labels["validation"], decisions[candidate]["validation"]),
                "test": measure(labels["test"], decisions[candidate]["test"]),
                "test_average_precision": float(average_precision_score(labels["test"], ranked["test"])) if not gated else None,
                "test_37_fp_diagnostic": measure(labels["test"], evaluation["test"] >= threshold_at_fpr(
                    labels["test"], evaluation["test"], FALSE_POSITIVE_BUDGET)),
            }

    selected = max(results, key=lambda name: (results[name]["validation"]["tp"], -results[name]["validation"]["fp"]))
    verification = {"status": "recorded_outcomes_unavailable"}
    if args.verification:
        outcomes = verification_outcomes(rows, args.verification)
        verification = {"status": "recorded_outcomes_evaluated", "metrics": {}}
        for name, part in partitions.items():
            requested = screen[name]
            observed = outcomes.loc[part].to_numpy()
            final_alerts = requested & (observed != "passed")
            verification["metrics"][name] = {
                "screened": int(requested.sum()), "available": int((requested & (observed != "unavailable")).sum()),
                "failed": int((requested & (observed == "failed")).sum()),
                "after_verification": measure(labels[name], final_alerts),
            }

    data_hash = file_sha256(args.input)
    report = {
        "data_sha256": data_hash, "transactions": len(rows), "unique_users": int(rows["user_id"].nunique()),
        "counts": {name: {"rows": len(values), "fraud": int(values.sum())} for name, values in labels.items()},
        "train_end": train_end.isoformat(), "validation_end": validation_end.isoformat(),
        "targets": {"precision": TARGET_PRECISION, "recall": TARGET_RECALL, "fpr_budget": FALSE_POSITIVE_BUDGET},
        "history_feature_names": list(context.columns), "selected_on_validation": selected,
        "required_screen_recall_on_validation": SCREEN_RECALL,
        "screen": {name: measure(labels[name], alerts) for name, alerts in screen.items()},
        "models": results, "recorded_verification": verification,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(f"Selected {selected}: {results[selected]['test']}")
    print(f"Wrote {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/Fraud_Data.csv"))
    parser.add_argument("--model-dir", type=Path, default=Path("data/experiments"))
    parser.add_argument("--output", type=Path, default=Path("data/experiments/ecommerce_target_pipeline.json"))
    parser.add_argument("--verification", type=Path,
                        help="CSV of transaction_id, verification_result, verification_available_at, decision_at")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    run(args)


if __name__ == "__main__":
    main()
