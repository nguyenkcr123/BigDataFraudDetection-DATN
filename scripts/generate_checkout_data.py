"""Checkout synthetic data generator calibrated strictly on pre-test training data.

Models the latent multi-regime Ecommerce Checkout Data Generating Process (DGP)
discovered from the pre-2024-09-01 training partition ONLY (zero test leakage),
supporting both faithful IID population synthesis and boundary-focused hard-example
oversampling around decision manifolds.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd


COUNTRIES = ("US", "GB", "FR", "NL", "TR", "PL", "RO", "DE", "ES", "IT")
COUNTRY_WEIGHTS = np.array([0.1082, 0.1021, 0.1012, 0.1008, 0.1003, 0.1000, 0.0984, 0.0970, 0.0964, 0.0956])
COUNTRY_WEIGHTS = COUNTRY_WEIGHTS / COUNTRY_WEIGHTS.sum()

COUNTRY_FRAUD_MULT = {
    "TR": 1.26, "RO": 1.09, "PL": 1.06, "ES": 1.05, "US": 1.04,
    "FR": 0.99, "IT": 0.96, "GB": 0.96, "NL": 0.81, "DE": 0.76,
}
MERCHANTS = ("travel", "electronics", "fashion", "gaming", "grocery")
MERCHANT_FRAUD_MULT = {
    "travel": 1.05, "electronics": 1.02, "fashion": 1.02, "gaming": 0.98, "grocery": 0.93,
}


def generate_checkout_dataset(
    n_users: int = 6000,
    seed: int = 1001,
    boundary_focus: float = 0.0,
    start_time: str = "2024-01-01T00:00:00Z",
    days_span: int = 244,
    user_id_offset: int = 100_000,
    tx_id_offset: int = 10_000_000,
) -> pd.DataFrame:
    """Generate realistic synthetic Ecommerce Checkout transactions.

    Parameters
    ----------
    n_users : int
        Number of distinct users to simulate (~50 transactions per user).
    seed : int
        Random seed for reproducibility.
    boundary_focus : float
        Fraction in [0, 0.5] of users/events concentrated near decision boundaries
        (account_age_days near 90, amount near 5.0, shipping_distance_km near 500/750/2500,
        moderate amt_ratio 2.0-6.0) to sharpen tree/neural splits without label rules.
    """
    rng = np.random.default_rng(seed)
    countries_arr = np.array(COUNTRIES, dtype=object)
    merchants_arr = np.array(MERCHANTS, dtype=object)

    # 1. Sample user-level latent attributes
    user_ids = np.arange(user_id_offset, user_id_offset + n_users, dtype=np.int64)
    user_country_idx = rng.choice(len(COUNTRIES), size=n_users, p=COUNTRY_WEIGHTS)
    user_countries = countries_arr[user_country_idx]
    tx_counts = np.clip(rng.poisson(50.0, size=n_users), 40, 60).astype(np.int64)

    # User baseline spend ~ LogNormal calibrated to pre-test median ~90, mean ~148
    avg_amounts = np.round(np.clip(rng.lognormal(mean=4.51, sigma=0.92, size=n_users), 3.60, 4500.0), 2)

    # User regimes: ~2.1% synthetic fraudster accounts (age 1..90), ~29.1% compromised (1..3 frauds), ~68.8% clean
    u_rand = rng.random(n_users)
    synth_rate = 0.021 + 0.04 * boundary_focus
    comp_rate = 0.291 + 0.10 * boundary_focus
    is_synth_user = u_rand < synth_rate
    is_comp_user = (~is_synth_user) & (u_rand < synth_rate + comp_rate)

    ages = np.empty(n_users, dtype=np.int64)
    n_synth = int(is_synth_user.sum())
    n_norm_age = n_users - n_synth
    ages[is_synth_user] = rng.integers(1, 91, size=n_synth)
    ages[~is_synth_user] = rng.integers(90, 1891, size=n_norm_age)

    if boundary_focus > 0:
        # Concentrate a subset of normal & synth users near age 75..105 boundary
        near_mask = rng.random(n_users) < boundary_focus
        n_near_s = int((near_mask & is_synth_user).sum())
        n_near_n = int((near_mask & ~is_synth_user).sum())
        if n_near_s:
            ages[near_mask & is_synth_user] = rng.integers(75, 91, size=n_near_s)
        if n_near_n:
            ages[near_mask & ~is_synth_user] = rng.integers(90, 115, size=n_near_n)

    total_rows = int(tx_counts.sum())

    # Expand user-level arrays to transaction-level
    rep_user_id = np.repeat(user_ids, tx_counts)
    rep_age = np.repeat(ages, tx_counts)
    rep_total_tx = np.repeat(tx_counts, tx_counts)
    rep_avg_amt = np.repeat(avg_amounts, tx_counts)
    rep_country_idx = np.repeat(user_country_idx, tx_counts)
    rep_country = countries_arr[rep_country_idx]
    rep_is_synth = np.repeat(is_synth_user, tx_counts)

    # Assign fraud labels per user regime
    is_fraud = np.zeros(total_rows, dtype=np.int64)
    offsets = np.r_[0, np.cumsum(tx_counts)]
    for i in range(n_users):
        s, e = offsets[i], offsets[i + 1]
        m = e - s
        c_mult = COUNTRY_FRAUD_MULT[user_countries[i]]
        if is_synth_user[i]:
            p_f = np.clip(0.495 * (0.85 + 0.15 * c_mult), 0.35, 0.62)
            is_fraud[s:e] = (rng.random(m) < p_f).astype(np.int64)
        elif is_comp_user[i]:
            k = int(rng.choice([1, 2, 3], p=[0.33, 0.34, 0.33]))
            if rng.random() < (c_mult - 1.0) * 0.5 and k < 3:
                k += 1
            chosen = rng.choice(m, size=min(k, m), replace=False)
            is_fraud[s + chosen] = 1

    fraud_mask = is_fraud == 1
    norm_mask = ~fraud_mask
    n_f = int(fraud_mask.sum())
    n_n = int(norm_mask.sum())

    # 2. Sample channel & merchant_category
    channel = np.empty(total_rows, dtype=object)
    channel[norm_mask] = np.where(rng.random(n_n) < 0.502, "web", "app")
    channel[fraud_mask] = np.where(rng.random(n_f) < 0.821, "web", "app")

    m_probs_f = np.array([MERCHANT_FRAUD_MULT[m] for m in MERCHANTS])
    m_probs_f /= m_probs_f.sum()
    merchant_category = np.empty(total_rows, dtype=object)
    merchant_category[norm_mask] = merchants_arr[rng.integers(0, len(MERCHANTS), size=n_n)]
    merchant_category[fraud_mask] = merchants_arr[rng.choice(len(MERCHANTS), size=n_f, p=m_probs_f)]

    # 3. Sample bin_country (domestic vs cross-border)
    dom_match = np.zeros(total_rows, dtype=bool)
    dom_match[norm_mask] = rng.random(n_n) < 0.9282
    dom_match[fraud_mask] = rng.random(n_f) < 0.5953

    bin_idx = rep_country_idx.copy()
    mismatch_idx = np.flatnonzero(~dom_match)
    if len(mismatch_idx):
        # Pick uniformly from the 9 other countries
        shifts = rng.integers(1, len(COUNTRIES), size=len(mismatch_idx))
        bin_idx[mismatch_idx] = (bin_idx[mismatch_idx] + shifts) % len(COUNTRIES)
    bin_country = countries_arr[bin_idx]

    # 4. Sample verification checks from exact 8-state joint distribution & promo_used
    promo_used = np.zeros(total_rows, dtype=np.int64)
    promo_used[norm_mask] = (rng.random(n_n) < 0.1500).astype(np.int64)
    synth_fraud = fraud_mask & rep_is_synth
    comp_fraud = fraud_mask & (~rep_is_synth)
    promo_used[synth_fraud] = (rng.random(int(synth_fraud.sum())) < 0.493).astype(np.int64)
    promo_used[comp_fraud] = (rng.random(int(comp_fraud.sum())) < 0.158).astype(np.int64)

    # Joint 8-state (avs_match, cvv_result, three_ds_flag) calibrated on pre-test ONLY
    verif_states = np.array([
        (0, 0, 0), (0, 0, 1), (0, 1, 0), (0, 1, 1),
        (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1),
    ], dtype=np.int64)
    p_verif_norm = np.array([0.052232, 0.022708, 0.010228, 0.064333, 0.028957, 0.012715, 0.113648, 0.695179])
    p_verif_norm /= p_verif_norm.sum()
    p_verif_fraud = np.array([0.511031, 0.056760, 0.039600, 0.100509, 0.042240, 0.004903, 0.065812, 0.179145])
    p_verif_fraud /= p_verif_fraud.sum()

    v_norm = verif_states[rng.choice(8, size=n_n, p=p_verif_norm)]
    v_fraud = verif_states[rng.choice(8, size=n_f, p=p_verif_fraud)]

    avs_match = np.zeros(total_rows, dtype=np.int64)
    cvv_result = np.zeros(total_rows, dtype=np.int64)
    three_ds_flag = np.zeros(total_rows, dtype=np.int64)
    avs_match[norm_mask], cvv_result[norm_mask], three_ds_flag[norm_mask] = v_norm[:, 0], v_norm[:, 1], v_norm[:, 2]
    avs_match[fraud_mask], cvv_result[fraud_mask], three_ds_flag[fraud_mask] = v_fraud[:, 0], v_fraud[:, 1], v_fraud[:, 2]

    # 5. Sample shipping_distance_km from exact conditional support
    shipping_distance_km = np.empty(total_rows, dtype=np.float64)
    nd_mask = norm_mask & dom_match
    ni_mask = norm_mask & (~dom_match)
    fd_mask = fraud_mask & dom_match
    fi_mask = fraud_mask & (~dom_match)

    shipping_distance_km[nd_mask] = rng.uniform(0.0, 500.0, size=int(nd_mask.sum()))
    shipping_distance_km[ni_mask] = rng.uniform(500.0, 2500.0, size=int(ni_mask.sum()))
    shipping_distance_km[fd_mask] = rng.uniform(0.15, 750.0, size=int(fd_mask.sum()))
    shipping_distance_km[fi_mask] = rng.uniform(750.0, 3750.0, size=int(fi_mask.sum()))

    if boundary_focus > 0:
        # Oversample legitimate & fraud near distance boundaries (500, 750, 2500)
        b_nd = nd_mask & (rng.random(total_rows) < boundary_focus)
        b_ni = ni_mask & (rng.random(total_rows) < boundary_focus)
        shipping_distance_km[b_nd] = rng.uniform(470.0, 500.0, size=int(b_nd.sum()))
        shipping_distance_km[b_ni] = np.where(
            rng.random(int(b_ni.sum())) < 0.5,
            rng.uniform(730.0, 780.0, size=int(b_ni.sum())),
            rng.uniform(2450.0, 2500.0, size=int(b_ni.sum())),
        )

    shipping_distance_km = np.round(shipping_distance_km, 2)

    # 6. Sample amount across normal & 3 fraud attack modes (micro-probe, high-ticket, stealth)
    amount = np.empty(total_rows, dtype=np.float64)
    norm_mult = rng.lognormal(mean=0.0, sigma=0.485, size=n_n)
    amount[norm_mask] = np.maximum(5.00, np.round(rep_avg_amt[norm_mask] * norm_mult, 2))

    if boundary_focus > 0:
        b_amt_n = norm_mask & (rng.random(total_rows) < boundary_focus * 0.5)
        amount[b_amt_n] = np.round(rng.uniform(5.00, 5.50, size=int(b_amt_n.sum())), 2)

    f_mode = rng.random(n_f)
    f_avg = rep_avg_amt[fraud_mask]
    f_amt = np.empty(n_f, dtype=np.float64)
    m_probe = f_mode < 0.196
    m_bust = (f_mode >= 0.196) & (f_mode < 0.455)
    m_stealth = ~(m_probe | m_bust)

    f_amt[m_probe] = rng.uniform(1.00, 4.99, size=int(m_probe.sum()))
    f_amt[m_bust] = rng.uniform(1000.0, 3100.0, size=int(m_bust.sum())) * rng.uniform(0.95, 1.20, size=int(m_bust.sum()))
    f_amt[m_stealth] = np.maximum(5.00, f_avg[m_stealth] * rng.lognormal(mean=0.08, sigma=0.58, size=int(m_stealth.sum())))
    amount[fraud_mask] = np.round(f_amt, 2)

    # 7. Sample timestamps uniformly over horizon and sort per user for transaction_id assignment
    epoch = pd.Timestamp(start_time)
    sec_offsets = rng.integers(0, days_span * 86_400, size=total_rows)
    # Sort within each user so transaction_id mirrors real user-chronological IDs
    order_within_user = np.lexsort((sec_offsets, rep_user_id))
    timestamps = (epoch + pd.to_timedelta(sec_offsets[order_within_user], unit="s")).strftime("%Y-%m-%dT%H:%M:%SZ")

    out = pd.DataFrame({
        "transaction_id": np.arange(tx_id_offset, tx_id_offset + total_rows, dtype=np.int64),
        "user_id": rep_user_id[order_within_user],
        "account_age_days": rep_age[order_within_user],
        "total_transactions_user": rep_total_tx[order_within_user],
        "avg_amount_user": rep_avg_amt[order_within_user],
        "amount": amount[order_within_user],
        "country": rep_country[order_within_user],
        "bin_country": bin_country[order_within_user],
        "channel": channel[order_within_user],
        "merchant_category": merchant_category[order_within_user],
        "promo_used": promo_used[order_within_user],
        "avs_match": avs_match[order_within_user],
        "cvv_result": cvv_result[order_within_user],
        "three_ds_flag": three_ds_flag[order_within_user],
        "transaction_time": timestamps,
        "shipping_distance_km": shipping_distance_km[order_within_user],
        "is_fraud": is_fraud[order_within_user],
    })
    return out.sort_values("transaction_time", kind="stable", ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--users", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--boundary-focus", type=float, default=0.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    df = generate_checkout_dataset(n_users=args.users, seed=args.seed, boundary_focus=args.boundary_focus)
    df.to_csv(args.output, index=False)
    print(f"Generated {len(df):,} Checkout transactions ({df['is_fraud'].sum():,} fraud, {df['is_fraud'].mean():.4%}) -> {args.output}")


if __name__ == "__main__":
    main()
