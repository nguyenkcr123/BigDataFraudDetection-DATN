"""Score the frozen Checkout ensemble and apply an optional review policy."""

import argparse
import json
from pathlib import Path

from scripts.ecommerce_checkout import checkout_matrix


DEFAULT_MODEL = Path("data/experiments/checkout-ensemble-v1/checkout_ensemble_guarded.joblib")
CHECKOUT_HISTORY_RULES = frozenset({
    "history_spend_spike_failed_check",
    "history_spend_spike_without_3ds",
    "history_new_country_failed_check",
    "history_new_country_without_3ds",
    "history_burst_failed_check",
    "history_familiar_country_normal_amount",
    "history_familiar_channel_normal_amount",
    "history_familiar_country_both_checks_passed",
})


def checkout_ensemble_matrix(layout, rows):
    """Add the four features stored in the frozen CatBoost checkpoint's layout."""
    import numpy as np

    base = checkout_matrix(layout, rows)
    country = rows["country"].astype("string")
    issuer = rows["bin_country"].astype("string")
    extra = np.column_stack([
        (country.notna() & issuer.notna()).to_numpy(dtype=np.float32),
        country.eq(issuer).fillna(False).to_numpy(dtype=np.float32),
        np.log1p(rows["amount"].clip(lower=0).fillna(0)).to_numpy(),
        np.log1p(rows["shipping_distance_km"].clip(lower=0).fillna(0)).to_numpy(),
    ])
    return np.column_stack([base, extra]).astype(np.float32)


def checkout_ensemble_scores(bundle, rows, workers=1):
    forest = bundle["random_forest"].predict_proba(checkout_matrix(bundle["layout"], rows))[:, 1]
    boosted = bundle["catboost"].predict_proba(
        checkout_ensemble_matrix(bundle["layout"], rows), thread_count=workers,
    )[:, 1]
    return bundle["weights"]["random_forest"] * forest + bundle["weights"]["catboost"] * boosted


def _prior_checkout_window(rows, timestamp, fields):
    import numpy as np
    import pandas as pd

    present = rows[list(fields)].notna().all(axis=1).to_numpy() & timestamp.notna().to_numpy()
    indexes = np.flatnonzero(present)
    counts = np.zeros(len(rows), dtype=int)
    recent = np.zeros(len(rows), dtype=int)
    averages = np.full(len(rows), np.nan)
    if not len(indexes):
        return counts, recent, averages

    time = timestamp.array.asi8[indexes] // 1_000_000_000
    time -= time.min()
    stride = 1 << 36
    if time.max() >= stride:
        raise ValueError("Checkout history spans too wide a time range.")
    groups = pd.factorize(pd.MultiIndex.from_frame(rows.iloc[indexes][list(fields)]), sort=False)[0]
    order = np.lexsort((time, groups))
    time, groups, indexes = time[order], groups[order], indexes[order]
    positions = np.arange(len(order))
    new_group = np.r_[True, groups[1:] != groups[:-1]]
    new_time = new_group | np.r_[True, time[1:] != time[:-1]]
    start = np.maximum.accumulate(np.where(new_group, positions, 0))
    stop = np.maximum.accumulate(np.where(new_time, positions, 0))
    combined = groups.astype(np.int64) * stride + time
    start_24h = np.maximum(start, np.searchsorted(combined, combined - 86_400))
    past = stop - start
    amounts = pd.to_numeric(rows["amount"], errors="coerce").to_numpy(dtype=float, na_value=np.nan)[indexes]
    known = np.r_[0, np.cumsum(np.isfinite(amounts))]
    total = np.r_[0., np.cumsum(np.nan_to_num(amounts, nan=0.0, posinf=0.0, neginf=0.0))]
    available = known[stop] - known[start]
    counts[indexes] = past
    recent[indexes] = stop - start_24h
    averages[indexes] = np.where(available > 0, (total[stop] - total[start]) / np.maximum(available, 1), np.nan)
    return counts, recent, averages


def checkout_history(rows):
    """Summarize previous purchases in the supplied CSV, excluding tied timestamps."""
    import pandas as pd

    timestamp = pd.to_datetime(rows["transaction_time"], utc=True, errors="raise")
    # Normalize the timestamp unit before converting it to whole seconds.
    timestamp = timestamp.dt.as_unit("ns")
    count, last_day, mean_amount = _prior_checkout_window(rows, timestamp, ("user_id",))
    same_country, _, _ = _prior_checkout_window(rows, timestamp, ("user_id", "country"))
    same_channel, _, _ = _prior_checkout_window(rows, timestamp, ("user_id", "channel"))
    return pd.DataFrame({
        "count": count,
        "last_day": last_day,
        "mean_amount": mean_amount,
        "same_country": same_country,
        "same_channel": same_channel,
    }, index=rows.index)


def checkout_rule_masks(rows, history=None):
    """Group affirmative signals. Missing fields provide no evidence of failure or success."""
    import pandas as pd

    avs = pd.to_numeric(rows["avs_match"], errors="coerce")
    cvv = pd.to_numeric(rows["cvv_result"], errors="coerce")
    secure = pd.to_numeric(rows["three_ds_flag"], errors="coerce")
    card_country = rows["bin_country"].astype("string")
    country = rows["country"].astype("string")
    foreign = country.ne(card_country).fillna(False)
    domestic = country.eq(card_country).fillna(False)
    avs_failed, cvv_failed = avs.eq(0), cvv.eq(0)
    avs_passed, cvv_passed = avs.eq(1), cvv.eq(1)
    unsecured, secured = secure.eq(0), secure.eq(1)
    young = pd.to_numeric(rows["account_age_days"], errors="coerce").between(0, 30)
    reference = pd.to_numeric(rows["avg_amount_user"], errors="coerce")
    amount = pd.to_numeric(rows["amount"], errors="coerce")
    large = reference.gt(0) & amount.ge(3 * reference)

    masks = {
        "both_checks_failed": avs_failed & cvv_failed,
        "cvv_failed_without_3ds": cvv_failed & unsecured,
        "avs_failed_without_3ds": avs_failed & unsecured,
        "foreign_card_without_3ds": foreign & unsecured,
        "foreign_card_failed_check": foreign & (avs_failed | cvv_failed),
        "two_risk_signals_without_3ds": unsecured & (
            (avs_failed & cvv_failed) | (foreign & (avs_failed | cvv_failed))
        ),
        "young_account_failed_cvv": young & cvv_failed,
        "large_amount_failed_check": large & (avs_failed | cvv_failed),
        "both_checks_passed_with_3ds": avs_passed & cvv_passed & secured,
        "local_card_both_checks_passed": domestic & avs_passed & cvv_passed,
        "local_card_with_3ds": domestic & secured,
        "both_checks_passed": avs_passed & cvv_passed,
    }
    if history is not None:
        sufficient = history["count"].ge(3)
        historical_mean = history["mean_amount"]
        spike = historical_mean.gt(0) & amount.ge(2.5 * historical_mean)
        normal_amount = historical_mean.gt(0) & amount.le(1.5 * historical_mean)
        new_country = country.notna() & history["same_country"].eq(0)
        familiar_country = history["same_country"].ge(2)
        familiar_channel = history["same_channel"].ge(2)
        failed_check = avs_failed | cvv_failed
        masks.update({
            "history_spend_spike_failed_check": sufficient & spike & failed_check,
            "history_spend_spike_without_3ds": sufficient & spike & unsecured,
            "history_new_country_failed_check": sufficient & new_country & failed_check,
            "history_new_country_without_3ds": sufficient & new_country & unsecured,
            "history_burst_failed_check": history["last_day"].ge(2) & failed_check,
            "history_familiar_country_normal_amount": sufficient & familiar_country & normal_amount,
            "history_familiar_channel_normal_amount": sufficient & familiar_channel & normal_amount,
            "history_familiar_country_both_checks_passed": sufficient & familiar_country & avs_passed & cvv_passed,
        })
    return {name: mask.fillna(False) for name, mask in masks.items()}


def adjusted_checkout_scores(scores, masks, *, risk_rule=None, boost=0.0, trusted_rule=None, penalty=0.0):
    """Adjust confidence without bypassing the score threshold."""
    import numpy as np

    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all() or (scores < 0).any() or (scores > 1).any():
        raise ValueError("Checkout scores must be finite probabilities.")
    if not 0 <= boost <= 0.1 or not 0 <= penalty <= 0.1:
        raise ValueError("Checkout rule adjustments must be between 0 and 0.1.")
    for rule, adjustment in ((risk_rule, boost), (trusted_rule, penalty)):
        if not rule and adjustment:
            raise ValueError("A rule name is required for a nonzero adjustment.")
        if rule and len(masks[rule]) != len(scores):
            raise ValueError("Checkout rule masks must match the number of scores.")
    adjusted = scores.copy()
    if risk_rule:
        adjusted[np.asarray(masks[risk_rule], dtype=bool)] += boost
    if trusted_rule:
        adjusted[np.asarray(masks[trusted_rule], dtype=bool)] -= penalty
    return np.clip(adjusted, 0, 1)


def score_checkout(rows, bundle, policy=None):
    import numpy as np

    scores = checkout_ensemble_scores(bundle, rows)
    policy = policy or {}
    threshold = policy.get("threshold", bundle["threshold"])
    if not np.isfinite(threshold) or not 0 <= threshold <= np.nextafter(1.0, np.inf):
        raise ValueError("Invalid checkout alert threshold.")
    rule = policy.get("rule")
    history = (
        checkout_history(rows)
        if rule and CHECKOUT_HISTORY_RULES.intersection((rule["risk_rule"], rule["trusted_rule"]))
        else None
    )
    adjusted = adjusted_checkout_scores(scores, checkout_rule_masks(rows, history), **rule) if rule else scores
    flagged = adjusted >= threshold
    rule_effect = flagged.astype(np.int8) - (scores >= threshold).astype(np.int8)
    return scores, adjusted, flagged, rule_effect


def main():
    import joblib
    import pandas as pd

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model", default=DEFAULT_MODEL, type=Path)
    parser.add_argument("--policy", type=Path, help="Use the rule and threshold in this JSON file.")
    args = parser.parse_args()
    if args.output.resolve() == args.input.resolve():
        parser.error("Choose a different output CSV.")
    rows = pd.read_csv(args.input)
    bundle = joblib.load(args.model)
    file_policy = json.loads(args.policy.read_text(encoding="utf-8")) if args.policy else None
    if file_policy and file_policy["model_version"] != bundle["version"]:
        parser.error("The rule was calibrated for a different model version.")
    scores, adjusted, flags, rule_effect = score_checkout(rows, bundle, file_policy)
    pd.DataFrame({
        "transaction_id": rows["transaction_id"],
        "ensemble_score": scores,
        "adjusted_score": adjusted,
        "is_fraud_detected": flags.astype(int),
        "rule_effect": rule_effect,
    }).to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
