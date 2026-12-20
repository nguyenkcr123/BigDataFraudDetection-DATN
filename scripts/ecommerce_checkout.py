"""Checkout CSV replay and portable LightGBM inference."""

import csv
from datetime import datetime, timezone
from functools import lru_cache
import math


CHECKOUT_SOURCE = "checkout"
CHECKOUT_NUMERIC = (
    "account_age_days", "total_transactions_user", "avg_amount_user", "amount", "shipping_distance_km",
    "promo_used", "avs_match", "cvv_result", "three_ds_flag",
)
CHECKOUT_CATEGORICAL = ("country", "bin_country", "channel", "merchant_category")
CHECKOUT_MODEL_NUMERIC = (*CHECKOUT_NUMERIC, "purchase_hour", "purchase_day", "amount_to_mean_card")
CHECKOUT_MODEL_NAMES = {
    "decision_tree": "Decision Tree", "random_forest": "Random Forest", "lightgbm": "LightGBM",
}


def checkout_estimators(workers, seed=42):
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    return {
        "decision_tree": DecisionTreeClassifier(max_depth=10, min_samples_leaf=50, random_state=seed),
        "random_forest": RandomForestClassifier(n_estimators=120, max_depth=12, min_samples_leaf=10,
                                                 random_state=seed, n_jobs=workers),
        "lightgbm": LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, min_child_samples=80,
                                   random_state=seed, n_jobs=workers, deterministic=True, force_col_wise=True, verbosity=-1),
    }


def utc_timestamp(value):
    moment = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return moment.replace(tzinfo=timezone.utc) if moment.tzinfo is None else moment.astimezone(timezone.utc)


def checkout_events(path, min_purchase_time=None):
    start = (utc_timestamp(min_purchase_time.isoformat()) if min_purchase_time is not None else None)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {*CHECKOUT_NUMERIC, *CHECKOUT_CATEGORICAL, "transaction_time", "transaction_id", "user_id"}
        if missing := required - set(reader.fieldnames or ()):
            raise ValueError(f"Checkout CSV is missing columns: {', '.join(sorted(missing))}")
        rows = sorted(((utc_timestamp(row["transaction_time"]), row) for row in reader), key=lambda item: item[0])
    for purchase, row in rows:
        if start is not None and purchase < start:
            continue
        values = {name: float(row[name]) if row[name] else None for name in CHECKOUT_NUMERIC}
        if values["amount"] is None or values["amount"] < 0 or any(
            value is not None and not math.isfinite(value) for value in values.values()
        ):
            raise ValueError(f"Invalid checkout amount or feature for {row['transaction_id']}")
        yield {
            **values, **{name: row[name] or None for name in CHECKOUT_CATEGORICAL},
            "transaction_time": purchase.isoformat(), "checkout_transaction_id": row["transaction_id"],
            "step": int(purchase.timestamp()) // 3600, "type": "ECOMMERCE",
            "nameOrig": f"CHECKOUT-{row['user_id']}", "nameDest": "ECOMMERCE",
            "isFraud": int(row["is_fraud"]) if row.get("is_fraud") else None,
        }


def checkout_features(rows):
    import pandas as pd

    purchase = pd.to_datetime(rows["transaction_time"], utc=True, errors="coerce")
    frame = rows[list(CHECKOUT_NUMERIC + CHECKOUT_CATEGORICAL)]
    average = pd.to_numeric(frame["avg_amount_user"], errors="coerce")
    return frame.assign(
        purchase_hour=purchase.dt.hour,
        purchase_day=purchase.dt.dayofweek,
        amount_to_mean_card=frame["amount"].div(average.where(average.gt(0))),
    )


@lru_cache(maxsize=2)
def checkout_booster(model_text):
    from lightgbm import Booster

    return Booster(model_str=model_text)


def checkout_matrix(bundle, rows):
    import numpy as np

    frame = checkout_features(rows)
    numeric = frame[list(CHECKOUT_MODEL_NUMERIC)].to_numpy(dtype=float, na_value=np.nan)
    inputs = [np.where(np.isnan(numeric), bundle["medians"], numeric)]
    for name, categories in zip(CHECKOUT_CATEGORICAL, bundle["categories"]):
        values = frame[name].astype("string")
        for category in categories:
            matches = values.isna() if category is None else values.eq(category).fillna(False)
            inputs.append(matches.to_numpy(dtype=bool)[:, None])
    return np.concatenate(inputs, axis=1)


def checkout_scores(bundle, rows):
    return checkout_booster(bundle["model_text"]).predict(checkout_matrix(bundle, rows), num_threads=1)


def checkout_comparison_scores(bundle, rows):
    matrix = checkout_matrix(bundle, rows)
    scores = {name: model.predict_proba(matrix)[:, 1] for name, model in bundle["comparison_models"].items()}
    scores["lightgbm"] = checkout_booster(bundle["model_text"]).predict(matrix, num_threads=1)
    return scores
