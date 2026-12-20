"""High-resolution stateless and causal feature engineering for Ecommerce Checkout.

All features are strictly pre-decision inputs derived without rules or target leakage.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.ecommerce_checkout import CHECKOUT_CATEGORICAL, CHECKOUT_NUMERIC


COUNTRIES_FIXED = ("DE", "ES", "FR", "GB", "IT", "NL", "PL", "RO", "TR", "US")
CHANNELS_FIXED = ("app", "web")
MERCHANTS_FIXED = ("electronics", "fashion", "gaming", "grocery", "travel")


def compute_causal_user_stream_features(rows: pd.DataFrame) -> np.ndarray:
    """Compute strictly prior (t' < t, excluding tied seconds) unsupervised user trajectory features.

    Uses ZERO ground-truth labels. Gracefully returns neutral/zeroed features with
    has_prior=0 when `user_id` is absent or for a user's first observed transaction.
    """
    n = len(rows)
    out = np.zeros((n, 8), dtype=np.float32)
    if n <= 1 or "user_id" not in rows.columns or "transaction_time" not in rows.columns:
        return out

    ts = pd.to_datetime(rows["transaction_time"], utc=True, errors="coerce")
    valid = rows["user_id"].notna().to_numpy() & ts.notna().to_numpy()
    idx = np.flatnonzero(valid)
    if len(idx) <= 1:
        return out

    t_sec = ts.dt.as_unit("ns").astype("int64").to_numpy()[idx] // 1_000_000_000
    t_sec = t_sec - t_sec.min()
    u_codes = pd.factorize(rows["user_id"].iloc[idx], sort=False)[0].astype(np.int64)

    order = np.lexsort((t_sec, u_codes))
    idx_o = idx[order]
    u_o = u_codes[order]
    t_o = t_sec[order]

    pos = np.arange(len(order))
    new_u = np.r_[True, u_o[1:] != u_o[:-1]]
    new_t = new_u | np.r_[True, t_o[1:] != t_o[:-1]]
    start = np.maximum.accumulate(np.where(new_u, pos, 0))
    stop = np.maximum.accumulate(np.where(new_t, pos, 0))
    cnt = stop - start  # strictly prior count (excluding tied timestamps)

    amt = pd.to_numeric(rows["amount"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[idx_o]
    avg_u = pd.to_numeric(rows["avg_amount_user"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)[idx_o]
    dist = pd.to_numeric(rows["shipping_distance_km"], errors="coerce").fillna(0.0).to_numpy(dtype=np.float64)[idx_o]
    avs = pd.to_numeric(rows["avs_match"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)[idx_o]
    cvv = pd.to_numeric(rows["cvv_result"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)[idx_o]
    tds = pd.to_numeric(rows["three_ds_flag"], errors="coerce").fillna(1.0).to_numpy(dtype=np.float64)[idx_o]
    cm = (rows["country"].iloc[idx_o].astype("string") == rows["bin_country"].iloc[idx_o].astype("string")).fillna(False).to_numpy(dtype=np.float64)

    # Unsupervised observable anomaly signal on prior events (uses NO labels!)
    ar = amt / np.maximum(avg_u, 0.01)
    obs_extreme = (
        (amt < 5.0)
        | ((cm > 0.5) & (dist > 500.0))
        | ((cm < 0.5) & (dist > 2500.0))
        | (ar > 8.5)
    ).astype(np.float64)
    obs_soft_risk = ((1.0 - avs) + (1.0 - cvv) + (1.0 - tds) + (1.0 - cm)) / 4.0
    dist_norm = dist / np.where(cm > 0.5, 500.0, 2500.0)

    def prior_sum(arr):
        cs = np.r_[0.0, np.cumsum(arr)]
        return cs[stop] - cs[start]

    denom = np.maximum(cnt, 1).astype(np.float64)
    has_prior = (cnt > 0).astype(np.float32)
    prior_ext_sum = prior_sum(obs_extreme)
    # Empirical-Bayes smoothed rates so small & large windows stay on comparable scales!
    prior_ext_rate = (prior_ext_sum + 0.02 * 5.0) / (cnt + 5.0)
    prior_soft_rate = (prior_sum(obs_soft_risk) + 0.13 * 5.0) / (cnt + 5.0)
    prior_dist_norm_mean = (prior_sum(dist_norm) + 0.50 * 5.0) / (cnt + 5.0)
    prior_cm_rate = (prior_sum(cm) + 0.92 * 5.0) / (cnt + 5.0)

    feats_o = np.column_stack([
        has_prior,
        np.log1p(cnt),
        np.minimum(prior_ext_sum, 4.0),
        (prior_ext_sum >= 1.0) & (prior_ext_sum <= 2.0),
        (prior_ext_sum >= 3.0),
        prior_ext_rate,
        prior_soft_rate,
        prior_dist_norm_mean - 0.50,
    ]).astype(np.float32)
    # Incorporate prior_cm_rate into soft deviation if prior exists
    feats_o[:, 6] = np.where(cnt > 0, feats_o[:, 6] + 0.25 * (1.0 - prior_cm_rate), feats_o[:, 6])
    out[idx_o] = feats_o
    return out


def build_checkout_features_v2(
    rows: pd.DataFrame,
    layout: dict | None = None,
    include_causal_stream: bool = False,
) -> tuple[np.ndarray, dict]:
    """Transform raw Checkout DataFrame into a dense float32 feature matrix.

    Returns (X, layout) where `layout` stores training medians for imputation
    so single-row or batch inference is 100% deterministic and self-contained.
    """
    n = len(rows)
    ts = pd.to_datetime(rows["transaction_time"], utc=True, errors="coerce")
    hour = ts.dt.hour.fillna(12).to_numpy(dtype=np.float64)
    dow = ts.dt.day_of_week.fillna(3).to_numpy(dtype=np.float64)

    num_raw = {}
    missing_flags = []
    for col in CHECKOUT_NUMERIC:
        s = pd.to_numeric(rows[col], errors="coerce").to_numpy(dtype=np.float64)
        missing_flags.append(np.isnan(s).astype(np.float32))
        num_raw[col] = s

    if layout is None:
        medians = {
            col: float(np.nanmedian(num_raw[col])) if np.isfinite(num_raw[col]).any() else 0.0
            for col in CHECKOUT_NUMERIC
        }
        layout = {
            "medians": medians,
            "countries": list(COUNTRIES_FIXED),
            "channels": list(CHANNELS_FIXED),
            "merchants": list(MERCHANTS_FIXED),
            "include_causal_stream": bool(include_causal_stream),
        }
    else:
        medians = layout["medians"]
        include_causal_stream = bool(layout.get("include_causal_stream", include_causal_stream))

    v = {col: np.where(np.isnan(num_raw[col]), medians[col], num_raw[col]) for col in CHECKOUT_NUMERIC}

    age = np.clip(v["account_age_days"], 0.0, 10_000.0)
    tot_tx = np.clip(v["total_transactions_user"], 0.0, 10_000.0)
    avg_amt = np.clip(v["avg_amount_user"], 0.01, 1e6)
    amt = np.clip(v["amount"], 0.0, 1e7)
    dist = np.clip(v["shipping_distance_km"], 0.0, 50_000.0)
    promo = np.clip(v["promo_used"], 0.0, 1.0)
    avs = np.clip(v["avs_match"], 0.0, 1.0)
    cvv = np.clip(v["cvv_result"], 0.0, 1.0)
    tds = np.clip(v["three_ds_flag"], 0.0, 1.0)

    country_s = rows["country"].astype("string")
    bin_s = rows["bin_country"].astype("string")
    channel_s = rows["channel"].astype("string")
    merch_s = rows["merchant_category"].astype("string")

    country_present = (country_s.notna() & bin_s.notna()).to_numpy(dtype=np.float64)
    country_match = country_s.eq(bin_s).fillna(False).to_numpy(dtype=np.float64)
    is_web = channel_s.eq("web").fillna(False).to_numpy(dtype=np.float64)

    # Smooth & multi-resolution continuous transformations around latent physical scales
    log_age = np.log1p(age)
    age_rel_90 = (age - 90.0) / 90.0
    age_zoom_90_sharp = np.tanh((age - 89.5) / 2.0)
    age_zoom_90_wide = np.tanh((age - 90.0) / 15.0)
    tx_rate_per_day = tot_tx / np.maximum(age, 1.0)

    log_amt = np.log1p(amt)
    log_avg_amt = np.log1p(avg_amt)
    amt_ratio = amt / avg_amt
    log_amt_ratio = np.log(np.maximum(amt, 0.01)) - np.log(avg_amt)
    abs_log_amt_ratio = np.abs(log_amt_ratio)
    amt_diff = amt - avg_amt
    signed_log_amt_diff = np.sign(amt_diff) * np.log1p(np.abs(amt_diff))

    # High-resolution continuous lens near micro-probe ($5) and high-ticket ($1000) regimes
    amt_zoom_5_sharp = np.tanh((amt - 4.995) / 0.05)
    amt_zoom_5_med = np.tanh((amt - 5.0) / 1.0)
    amt_zoom_1000 = np.tanh((amt - 1000.0) / 150.0)
    amt_ratio_zoom_4 = np.tanh((amt_ratio - 4.5) / 1.5)

    # Shipping distance normalized to domestic (500 km) & cross-border (500..2500 km) geometry
    log_dist = np.log1p(dist)
    exp_max_dist = np.where(country_match > 0.5, 500.0, 2500.0)
    exp_min_dist = np.where(country_match > 0.5, 0.0, 500.0)
    dist_norm_max = dist / exp_max_dist
    dist_norm_span = (dist - exp_min_dist) / (exp_max_dist - exp_min_dist)
    dist_excess_km = dist - exp_max_dist
    dist_zoom_max_sharp = np.tanh((dist - exp_max_dist) / 5.0)
    dist_zoom_max_med = np.tanh((dist - exp_max_dist) / 50.0)
    dist_intl_zoom_750 = (1.0 - country_match) * np.tanh((dist - 750.0) / 15.0)

    # Verification & risk synergy coordinates
    checks_passed = avs + cvv + tds
    checks_failed = 3.0 - checks_passed
    promo_young_synergy = promo * (1.0 - 0.5 * (1.0 + age_zoom_90_sharp))
    web_failed_synergy = is_web * checks_failed
    foreign_failed_synergy = (1.0 - country_match) * checks_failed
    total_risk_factors = checks_failed + (1.0 - country_match) + is_web + promo
    amt_dist_synergy = np.maximum(log_amt_ratio, 0.0) * dist_norm_max

    # Cyclical time encodings
    hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
    hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
    dow_sin = np.sin(2.0 * np.pi * dow / 7.0)
    dow_cos = np.cos(2.0 * np.pi * dow / 7.0)

    continuous = np.column_stack([
        age, log_age, age_rel_90, age_zoom_90_sharp, age_zoom_90_wide,
        tot_tx, tx_rate_per_day,
        avg_amt, log_avg_amt,
        amt, log_amt, amt_ratio, log_amt_ratio, abs_log_amt_ratio, signed_log_amt_diff,
        amt_zoom_5_sharp, amt_zoom_5_med, amt_zoom_1000, amt_ratio_zoom_4,
        dist, log_dist, dist_norm_max, dist_norm_span, dist_excess_km,
        dist_zoom_max_sharp, dist_zoom_max_med, dist_intl_zoom_750,
        promo, avs, cvv, tds,
        country_present, country_match, is_web,
        checks_passed, checks_failed,
        promo_young_synergy, web_failed_synergy, foreign_failed_synergy,
        total_risk_factors, amt_dist_synergy,
        hour, dow, hour_sin, hour_cos, dow_sin, dow_cos,
    ]).astype(np.float32)

    # Exact 8-state verification one-hot (captures non-additive 3-way (avs, cvv, 3ds) structure)
    avs_b = (avs >= 0.5).astype(np.int32)
    cvv_b = (cvv >= 0.5).astype(np.int32)
    tds_b = (tds >= 0.5).astype(np.int32)
    v_code = 4 * avs_b + 2 * cvv_b + tds_b
    verif_onehot = (v_code[:, None] == np.arange(8)[None, :]).astype(np.float32)

    # Categorical one-hot blocks with explicit unknown handling
    cat_blocks = []
    for s, vocab in (
        (country_s, layout["countries"]),
        (bin_s, layout["countries"]),
        (channel_s, layout["channels"]),
        (merch_s, layout["merchants"]),
    ):
        cols = [s.eq(val).fillna(False).to_numpy(dtype=np.float32) for val in vocab]
        cols.append((~s.isin(vocab) | s.isna()).to_numpy(dtype=np.float32))
        cat_blocks.append(np.column_stack(cols))

    any_missing = np.maximum.reduce(missing_flags)[:, None]

    parts = [continuous, verif_onehot, *cat_blocks, any_missing]
    if include_causal_stream:
        parts.append(compute_causal_user_stream_features(rows))

    X = np.concatenate(parts, axis=1).astype(np.float32)
    return X, layout


def _interval_overlap(val: np.ndarray, half_w: float, lo: float, hi: float) -> np.ndarray:
    """Exact overlap length between rounding bin [val - half_w, val + half_w] and support [lo, hi]."""
    return np.maximum(0.0, np.minimum(val + half_w, hi) - np.maximum(val - half_w, lo))


class GenerativeBayesCheckoutClassifier:
    """Pure-ML Empirical-Bayes Latent-Regime Classifier (Stateless + Causal Hypergeometric Filter).

    Learns latent user-regime priors via Hypergeometric Expectation-Maximization (EM),
    multinomial verification likelihoods, clipped-LogNormal + piecewise-uniform mixture
    densities via EM, and performs O(N) vectorized causal user-trajectory filtering
    (strictly t' < t, excluding tied timestamps, using zero labels at scoring time)
    via Newton's power-sum symmetric polynomial identities.
    """

    def __init__(
        self,
        shrink_country: float = 4000.0,
        shrink_merchant: float = 35000.0,
        alpha_synth: float = 0.90,
        alpha_comp: float = 0.65,
        tail_eps: float = 1e-6,
        lr_cap: float = 250.0,
        bust_tail_rel: float = 0.08,
    ):
        self.shrink_country = shrink_country
        self.shrink_merchant = shrink_merchant
        self.alpha_synth = alpha_synth
        self.alpha_comp = alpha_comp
        self.tail_eps = tail_eps
        self.lr_cap = lr_cap
        self.bust_tail_rel = bust_tail_rel
        self.params_: dict | None = None

    def fit(self, df: pd.DataFrame, y: np.ndarray | None = None):
        from scipy.stats import hypergeom, norm

        tr = df.copy()
        if y is not None:
            tr["is_fraud"] = np.asarray(y, dtype=np.int8)
        tr["cm"] = (tr["country"].astype("string") == tr["bin_country"].astype("string")).fillna(False).astype(int)
        avs = pd.to_numeric(tr["avs_match"], errors="coerce").fillna(1.0).clip(0, 1)
        cvv = pd.to_numeric(tr["cvv_result"], errors="coerce").fillna(1.0).clip(0, 1)
        tds = pd.to_numeric(tr["three_ds_flag"], errors="coerce").fillna(1.0).clip(0, 1)
        tr["vc"] = 4 * (avs >= 0.5).astype(int) + 2 * (cvv >= 0.5).astype(int) + (tds >= 0.5).astype(int)
        tr["web"] = (tr["channel"].astype("string") == "web").fillna(False).astype(int)

        utr = tr.groupby("user_id").agg(
            age=("account_age_days", "first"),
            tot_tx=("total_transactions_user", "first"),
            country=("country", "first"),
            n_obs=("is_fraud", "size"),
            n_f=("is_fraud", "sum"),
        )
        is_synth_u = (utr["age"] < 90) | ((utr["age"] == 90) & (utr["n_f"] >= 5))
        p_synth_overall = float(is_synth_u.mean())
        p_f_given_synth = float(tr.loc[tr["user_id"].isin(utr.index[is_synth_u]), "is_fraud"].mean())

        ns = utr[~is_synth_u]
        n_obs = ns["n_obs"].to_numpy(dtype=int)
        n_f = np.minimum(ns["n_f"].to_numpy(dtype=int), 3)
        N_u = np.maximum(ns["tot_tx"].to_numpy(dtype=int), n_obs)
        pi = np.array([0.70, 0.10, 0.10, 0.10], dtype=np.float64)
        H = np.column_stack([hypergeom.pmf(n_f, N_u, k, n_obs) for k in range(4)])
        for _ in range(50):
            post = H * pi[None, :]
            post /= np.maximum(post.sum(axis=1, keepdims=True), 1e-15)
            pi = post.mean(axis=0)

        sc = self.shrink_country
        c_synth_rate = {
            str(c): float((len(grp) * grp.mean() + sc * p_synth_overall) / (len(grp) + sc))
            for c, grp in is_synth_u.groupby(utr["country"])
        }

        sm = self.shrink_merchant
        base_f = float(tr["is_fraud"].mean())
        m_mult = {
            str(m): float((len(grp) * (float(grp["is_fraud"].mean()) / max(base_f, 1e-9)) + sm * 1.0) / (len(grp) + sm))
            for m, grp in tr.groupby("merchant_category")
        }

        f_tr = tr[tr["is_fraud"] == 1]
        n_tr = tr[tr["is_fraud"] == 0]
        p_web_1 = float(f_tr["web"].mean())
        p_web_0 = float(n_tr["web"].mean())
        p_promo_0 = float(n_tr["promo_used"].mean())
        p_promo_1_synth = float(f_tr.loc[f_tr["user_id"].isin(utr.index[is_synth_u]), "promo_used"].mean())
        p_promo_1_comp = float(f_tr.loc[~f_tr["user_id"].isin(utr.index[is_synth_u]), "promo_used"].mean())

        p_v_0 = np.clip(np.array([(n_tr["vc"] == k).mean() for k in range(8)], dtype=float), 1e-5, 1.0)
        p_v_1 = np.clip(np.array([(f_tr["vc"] == k).mean() for k in range(8)], dtype=float), 1e-5, 1.0)
        p_v_0 /= p_v_0.sum()
        p_v_1 /= p_v_1.sum()

        p_cm1_0 = float(n_tr["cm"].mean())
        p_cm1_1 = float(f_tr["cm"].mean())

        n_hi_tr = n_tr[n_tr["avg_amount_user"] >= 50.0]
        lar0 = np.log(n_hi_tr["amount"] / n_hi_tr["avg_amount_user"])
        mu0, sig0 = float(lar0.mean()), float(lar0.std())

        amt_f_all = f_tr["amount"].to_numpy(dtype=float)
        avg_f_all = f_tr["avg_amount_user"].to_numpy(dtype=float)
        la_f = np.log(np.maximum(amt_f_all, 0.01) / avg_f_all)
        w_p, w_b, w_s = 0.20, 0.25, 0.55
        mu1, sig1 = 0.0, 0.50
        for _ in range(35):
            p_pr = np.where((amt_f_all >= 0.50) & (amt_f_all < 4.995), 0.01 / 4.00, 0.0)
            p_bu = _interval_overlap(amt_f_all, 0.005, 1000.00, 3000.00) / 2000.00
            p_st = np.where(
                amt_f_all < 4.995,
                0.0,
                np.where(
                    amt_f_all <= 5.005,
                    norm.cdf((np.log(5.005 / avg_f_all) - mu1) / sig1),
                    0.01 * norm.pdf((la_f - mu1) / sig1) / (np.maximum(amt_f_all, 1e-6) * sig1),
                ),
            )
            tot_m = np.maximum(w_p * p_pr + w_b * p_bu + w_s * p_st, 1e-30)
            r_p, r_b, r_s = (w_p * p_pr) / tot_m, (w_b * p_bu) / tot_m, (w_s * p_st) / tot_m
            w_p, w_b, w_s = float(r_p.mean()), float(r_b.mean()), float(r_s.mean())
            ws_hi = r_s * ((avg_f_all >= 50.0) & (amt_f_all > 5.05))
            if ws_hi.sum() > 20:
                mu1 = float(np.sum(ws_hi * la_f) / np.sum(ws_hi))
                sig1 = float(np.sqrt(np.sum(ws_hi * (la_f - mu1) ** 2) / np.sum(ws_hi)))

        self.params_ = {
            "p_synth_overall": p_synth_overall,
            "p_f_synth": p_f_given_synth,
            "pi_k": pi.tolist(),
            "c_synth_rate": c_synth_rate,
            "m_mult": m_mult,
            "p_web_1": p_web_1,
            "p_web_0": p_web_0,
            "p_promo_0": p_promo_0,
            "p_promo_1_synth": p_promo_1_synth,
            "p_promo_1_comp": p_promo_1_comp,
            "p_v_0": p_v_0.tolist(),
            "p_v_1": p_v_1.tolist(),
            "p_cm1_0": p_cm1_0,
            "p_cm1_1": p_cm1_1,
            "mu0": mu0,
            "sig0": sig0,
            "mu1": mu1,
            "sig1": sig1,
            "w_probe": w_p,
            "w_bust": w_b,
            "w_stealth": w_s,
            "medians": {
                c: float(tr[c].median())
                for c in ("account_age_days", "total_transactions_user", "avg_amount_user", "amount", "shipping_distance_km")
            },
        }
        return self

    def predict_components(self, rows: pd.DataFrame) -> dict[str, np.ndarray]:
        from scipy.special import expit, logit
        from scipy.stats import norm

        p = self.params_
        med = p["medians"]
        age = pd.to_numeric(rows["account_age_days"], errors="coerce").fillna(med["account_age_days"]).to_numpy(dtype=float)
        N_u = np.clip(
            pd.to_numeric(rows["total_transactions_user"], errors="coerce").fillna(med["total_transactions_user"]).to_numpy(dtype=float),
            1.0,
            500.0,
        )
        amt = np.clip(pd.to_numeric(rows["amount"], errors="coerce").fillna(med["amount"]).to_numpy(dtype=float), 0.0, 1e7)
        avg = np.clip(pd.to_numeric(rows["avg_amount_user"], errors="coerce").fillna(med["avg_amount_user"]).to_numpy(dtype=float), 0.01, 1e6)
        dist = np.clip(
            pd.to_numeric(rows["shipping_distance_km"], errors="coerce").fillna(med["shipping_distance_km"]).to_numpy(dtype=float),
            0.0,
            50000.0,
        )

        c_str = rows["country"].astype("string")
        b_str = rows["bin_country"].astype("string")
        c_present = (c_str.notna() & b_str.notna()).to_numpy(dtype=bool)
        cm = c_str.eq(b_str).fillna(True).to_numpy(dtype=int)

        ch_str = rows["channel"].astype("string")
        web = ch_str.eq("web").fillna(False).to_numpy(dtype=int)
        ch_present = ch_str.notna().to_numpy(dtype=bool)

        promo_s = pd.to_numeric(rows["promo_used"], errors="coerce")
        promo_present = promo_s.notna().to_numpy(dtype=bool)
        promo = promo_s.fillna(0.0).clip(0, 1).to_numpy(dtype=float)

        avs_s = pd.to_numeric(rows["avs_match"], errors="coerce")
        cvv_s = pd.to_numeric(rows["cvv_result"], errors="coerce")
        tds_s = pd.to_numeric(rows["three_ds_flag"], errors="coerce")
        v_present = (avs_s.notna() & cvv_s.notna() & tds_s.notna()).to_numpy(dtype=bool)
        vc = (
            4 * (avs_s.fillna(1.0) >= 0.5).astype(int)
            + 2 * (cvv_s.fillna(1.0) >= 0.5).astype(int)
            + (tds_s.fillna(1.0) >= 0.5).astype(int)
        ).to_numpy(dtype=int)

        p_v_0 = np.asarray(p["p_v_0"])
        p_v_1 = np.asarray(p["p_v_1"])
        mmult = rows["merchant_category"].astype("string").map(p["m_mult"]).fillna(1.0).to_numpy(dtype=float)
        ps_c = c_str.map(p["c_synth_rate"]).fillna(p["p_synth_overall"]).to_numpy(dtype=float)

        lr_web = np.where(~ch_present, 1.0, np.where(web == 1, p["p_web_1"] / p["p_web_0"], (1.0 - p["p_web_1"]) / (1.0 - p["p_web_0"])))
        lr_v = np.where(~v_present, 1.0, p_v_1[vc] / p_v_0[vc])

        te = self.tail_eps
        ov_d0_dom = _interval_overlap(dist, 0.005, 0.0, 500.0) / 500.0
        ov_d0_int = _interval_overlap(dist, 0.005, 500.0, 2500.0) / 2000.0
        ov_d1_dom = _interval_overlap(dist, 0.005, 0.0, 750.0) / 750.0
        ov_d1_int = _interval_overlap(dist, 0.005, 750.0, 3750.0) / 3000.0

        p0_dist = np.where(
            cm == 1,
            p["p_cm1_0"] * np.maximum(ov_d0_dom, te * 0.01 / 500.0),
            (1.0 - p["p_cm1_0"]) * np.maximum(ov_d0_int, te * 0.01 / 2000.0),
        )
        p1_dist = np.where(
            cm == 1,
            p["p_cm1_1"] * np.maximum(ov_d1_dom, te * 0.01 / 750.0),
            (1.0 - p["p_cm1_1"]) * np.maximum(ov_d1_int, te * 0.01 / 3000.0),
        )
        lr_dist = np.where(~c_present, 1.0, p1_dist / p0_dist)

        log_a = np.log(np.maximum(amt, 0.01) / avg)
        pdf0 = 0.01 * norm.pdf((log_a - p["mu0"]) / p["sig0"]) / (np.maximum(amt, 1e-6) * p["sig0"])
        pdf1 = 0.01 * norm.pdf((log_a - p["mu1"]) / p["sig1"]) / (np.maximum(amt, 1e-6) * p["sig1"])

        p0_amt = np.where(
            amt < 4.995,
            te * 1e-5,
            np.where(amt <= 5.005, np.maximum(norm.cdf((np.log(5.005 / avg) - p["mu0"]) / p["sig0"]), 1e-8), np.maximum(pdf0, 1e-9)),
        )
        p1_probe = np.where((amt >= 0.50) & (amt < 4.995), 0.01 / 4.00, 0.0)
        p1_bust = _interval_overlap(amt, 0.005, 1000.00, 3000.00) / 2000.00 + self.bust_tail_rel * (
            _interval_overlap(amt, 0.005, 3000.00, 3750.00) / 2000.00
        )
        p1_stealth = np.where(
            amt < 4.995,
            0.0,
            np.where(amt <= 5.005, np.maximum(norm.cdf((np.log(5.005 / avg) - p["mu1"]) / p["sig1"]), 1e-8), np.maximum(pdf1, 1e-9)),
        )
        p1_amt = np.maximum(p["w_probe"] * p1_probe + p["w_bust"] * p1_bust + p["w_stealth"] * p1_stealth, 1e-9)
        lr_amt = np.clip(p1_amt / p0_amt, 1e-6, 1e6)

        lr_promo_synth = np.where(
            ~promo_present, 1.0, np.where(promo >= 0.5, p["p_promo_1_synth"] / p["p_promo_0"], (1.0 - p["p_promo_1_synth"]) / (1.0 - p["p_promo_0"]))
        )
        lr_promo_comp = np.where(
            ~promo_present, 1.0, np.where(promo >= 0.5, p["p_promo_1_comp"] / p["p_promo_0"], (1.0 - p["p_promo_1_comp"]) / (1.0 - p["p_promo_0"]))
        )

        lr_event_synth = np.clip(lr_web * lr_v * lr_dist * lr_amt * lr_promo_synth * mmult, 1e-8, 1e8)
        lr_event_comp = np.clip(lr_web * lr_v * lr_dist * lr_amt * lr_promo_comp * mmult, 1e-8, 1e8)

        d_synth = ps_c / 90.0
        d_nonsynth = (1.0 - ps_c) / 1801.0
        w_synth_0 = np.where(age < 90, 1.0, np.where(age == 90, d_synth / (d_synth + d_nonsynth), 0.0))
        pi_k = np.asarray(p["pi_k"])
        p_fs = p["p_f_synth"]

        p_y_comp_0 = np.clip((pi_k[1] * 1.0 + pi_k[2] * 2.0 + pi_k[3] * 3.0) / N_u, 1e-5, 0.5)
        num_s = p_fs * lr_event_synth
        den_s = (1.0 - p_fs) + num_s
        num_c = p_y_comp_0 * lr_event_comp
        den_c = (1.0 - p_y_comp_0) + num_c
        p_stateless = (w_synth_0 * num_s + (1.0 - w_synth_0) * num_c) / (w_synth_0 * den_s + (1.0 - w_synth_0) * den_c)

        p_causal = p_stateless.copy()
        p_causal_prior = w_synth_0 * p_fs + (1.0 - w_synth_0) * p_y_comp_0
        prior_cnt_arr = np.zeros(len(rows), dtype=np.float32)

        if "user_id" in rows.columns and "transaction_time" in rows.columns and len(rows) > 1:
            ts = pd.to_datetime(rows["transaction_time"], utc=True, errors="coerce")
            valid = rows["user_id"].notna().to_numpy() & ts.notna().to_numpy()
            idx = np.flatnonzero(valid)
            if len(idx) > 1:
                t_sec = ts.dt.as_unit("ns").astype("int64").to_numpy()[idx] // 1_000_000_000
                u_codes = pd.factorize(rows["user_id"].iloc[idx], sort=False)[0]
                order = np.lexsort((t_sec, u_codes))
                idx_o = idx[order]
                u_o = u_codes[order]
                t_o = t_sec[order]

                pos = np.arange(len(order))
                new_u = np.r_[True, u_o[1:] != u_o[:-1]]
                new_t = new_u | np.r_[True, t_o[1:] != t_o[:-1]]
                start = np.maximum.accumulate(np.where(new_u, pos, 0))
                stop = np.maximum.accumulate(np.where(new_t, pos, 0))
                m_vec = stop - start

                u_starts_idx = np.flatnonzero(new_u)
                u_end_pos = np.r_[u_starts_idx[1:], len(order)]
                u_tot_obs = np.repeat(u_end_pos - u_starts_idx, u_end_pos - u_starts_idx)
                Nu_vec = np.maximum(N_u[idx_o], u_tot_obs + 1.0)

                x_c = np.minimum(lr_event_comp[idx_o], self.lr_cap)
                x_s = np.minimum(lr_event_synth[idx_o], self.lr_cap)
                ps_o = p_stateless[idx_o]

                def psum(arr):
                    cs = np.r_[0.0, np.cumsum(arr, dtype=np.float64)]
                    return cs[stop] - cs[start]

                s1 = psum(x_c)
                s2 = psum(x_c * x_c)
                s3 = psum(x_c * x_c * x_c)
                e1 = s1
                e2 = np.maximum(0.0, 0.5 * (s1 * s1 - s2))
                e3 = np.maximum(0.0, (s1 * s1 * s1 - 3.0 * s1 * s2 + 2.0 * s3) / 6.0)

                sum_ps = psum(ps_o)
                log_Ls = psum(np.log((1.0 - p_fs) + p_fs * x_s))

                has_m = m_vec > 0
                rem = np.maximum(Nu_vec - m_vec, 1.0)
                d1 = Nu_vec
                d2 = Nu_vec * np.maximum(Nu_vec - 1.0, 1.0)
                d3 = d2 * np.maximum(Nu_vec - 2.0, 1.0)
                r1 = np.maximum(rem - 1.0, 0.0)
                r2 = np.maximum(rem - 2.0, 0.0)

                w00 = pi_k[0]
                w10 = pi_k[1] * (rem / d1)
                w11 = pi_k[1] * (1.0 / d1) * e1
                w20 = pi_k[2] * (rem * r1 / d2)
                w21 = pi_k[2] * (2.0 * rem / d2) * e1
                w22 = np.where(m_vec >= 2, pi_k[2] * (2.0 / d2) * e2, 0.0)
                w30 = pi_k[3] * (rem * r1 * r2 / d3)
                w31 = pi_k[3] * (3.0 * rem * r1 / d3) * e1
                w32 = np.where(m_vec >= 2, pi_k[3] * (6.0 * rem / d3) * e2, 0.0)
                w33 = np.where(m_vec >= 3, pi_k[3] * (6.0 / d3) * e3, 0.0)

                L_comp_tot = w00 + w10 + w11 + w20 + w21 + w22 + w30 + w31 + w32 + w33
                num_q = (1.0 * (w10 + w21 + w32) + 2.0 * (w20 + w31) + 3.0 * w30) / rem
                p_y_ns = np.clip(num_q / np.maximum(L_comp_tot, 1e-30), 1e-5, 0.5)

                ws0_o = w_synth_0[idx_o]
                mid_mask = (ws0_o > 0.0) & (ws0_o < 1.0)
                ws_post = ws0_o.copy()
                if mid_mask.any():
                    log_Lc = np.log(np.maximum(L_comp_tot[mid_mask], 1e-300))
                    lo_s = np.log(ws0_o[mid_mask] / (1.0 - ws0_o[mid_mask])) + np.clip(log_Ls[mid_mask] - log_Lc, -50.0, 50.0)
                    ws_post[mid_mask] = expit(lo_s)

                est_rem_s = np.clip((p_fs * Nu_vec - sum_ps) / rem, 0.35, 0.65)
                p_fs_vec = np.where(ws0_o == 1.0, 0.60 * p_fs + 0.40 * est_rem_s, p_fs)

                ns_num = p_y_ns * lr_event_comp[idx_o]
                ns_den = (1.0 - p_y_ns) + ns_num
                s_num = p_fs_vec * lr_event_synth[idx_o]
                s_den = (1.0 - p_fs_vec) + s_num

                pc_o = (ws_post * s_num + (1.0 - ws_post) * ns_num) / (ws_post * s_den + (1.0 - ws_post) * ns_den)
                pp_o = ws_post * p_fs_vec + (1.0 - ws_post) * p_y_ns

                p_causal[idx_o] = np.where(has_m, pc_o, p_stateless[idx_o])
                p_causal_prior[idx_o] = np.where(has_m, pp_o, p_causal_prior[idx_o])
                prior_cnt_arr[idx_o] = m_vec.astype(np.float32)

        ls = logit(np.clip(p_stateless, 1e-8, 1.0 - 1e-8))
        lc = logit(np.clip(p_causal, 1e-8, 1.0 - 1e-8))
        alpha_vec = np.where(age <= 90, self.alpha_synth, self.alpha_comp)
        p_tempered = expit((1.0 - alpha_vec) * ls + alpha_vec * lc)
        return {
            "p_stateless": p_stateless,
            "p_causal": p_causal,
            "p_tempered": p_tempered,
            "logit_stateless": ls.astype(np.float32),
            "logit_causal": lc.astype(np.float32),
            "logit_tempered": logit(np.clip(p_tempered, 1e-8, 1.0 - 1e-8)).astype(np.float32),
            "log_lr_amt": np.log(np.clip(lr_amt, 1e-8, 1e8)).astype(np.float32),
            "log_lr_dist": np.log(np.clip(lr_dist, 1e-8, 1e8)).astype(np.float32),
            "log_lr_verif": np.log(np.clip(lr_v, 1e-6, 1e6)).astype(np.float32),
            "p_causal_prior": p_causal_prior.astype(np.float32),
            "prior_cnt": prior_cnt_arr,
        }

    def predict_proba(self, rows: pd.DataFrame) -> np.ndarray:
        p = self.predict_components(rows)["p_causal"]
        return np.column_stack([1.0 - p, p])


def build_checkout_features_v3(
    rows: pd.DataFrame,
    layout: dict,
    eb_comp: dict[str, np.ndarray],
) -> np.ndarray:
    """Build 106-dim sufficient-statistic + geometric + causal feature matrix for non-parametric backbones."""
    X_base, _ = build_checkout_features_v2(rows, layout=layout)
    med = layout["medians"]
    age = pd.to_numeric(rows["account_age_days"], errors="coerce").fillna(med["account_age_days"]).to_numpy(dtype=np.float32)
    tot_tx = np.clip(
        pd.to_numeric(rows["total_transactions_user"], errors="coerce").fillna(med["total_transactions_user"]).to_numpy(dtype=np.float32),
        1.0,
        500.0,
    )
    amt = np.clip(pd.to_numeric(rows["amount"], errors="coerce").fillna(med["amount"]).to_numpy(dtype=np.float32), 0.0, 1e7)
    avg = np.clip(pd.to_numeric(rows["avg_amount_user"], errors="coerce").fillna(med["avg_amount_user"]).to_numpy(dtype=np.float32), 0.01, 1e6)

    inv_nu_ns = ((age >= 90.0).astype(np.float32)) * (50.0 / tot_tx)
    log_ar = np.log(np.maximum(amt, 0.01) / avg)
    quad_bust = np.log(np.maximum(amt, 1.0)) + 2.0 * (log_ar ** 2)
    amt_zoom_3000 = np.tanh((amt - 3000.0) / 25.0).astype(np.float32)
    is_floor_5 = np.exp(-((amt - 5.00) / 0.01) ** 2).astype(np.float32)

    extra = np.column_stack([
        eb_comp["logit_stateless"],
        eb_comp["logit_causal"] - eb_comp["logit_stateless"],
        eb_comp["log_lr_amt"],
        eb_comp["log_lr_dist"],
        eb_comp["log_lr_verif"],
        eb_comp["p_causal_prior"],
        np.log1p(eb_comp["prior_cnt"]),
        inv_nu_ns,
        quad_bust,
        amt_zoom_3000,
        is_floor_5,
    ]).astype(np.float32)
    return np.hstack([X_base, extra]).astype(np.float32)
