"""Train, calibrate, evaluate, and score the converged pure-model Ecommerce Checkout Champion.

Architecture: 8-Backbone Multi-Paradigm Pure ML Stack (ZERO rules at scoring time):
  1. GenerativeBayes Causal (Empirical-Bayes Latent-Regime Classifier with O(N) vectorized
     Hypergeometric-Bernoulli causal user trajectory filtering strictly over t' < t)
  2. GenerativeBayes Stateless (Exact clipped-LogNormal + piecewise-uniform EM density-ratio model)
  3. CatBoost Symmetric Oblivious Trees (depth=6, 512 borders) on 106-dim V3 manifold + Synthetic Aug
  4. CatBoost Lossguide Leaf-wise Trees (max_leaves=31, 512 borders) + Synthetic Aug
  5. XGBoost Second-Order Hist Trees (max_depth=5, 512 bins, portable UBJ booster) + Synthetic Aug
  6. LightGBM Leaf-wise High-Bin Trees (num_leaves=25, 511 bins, portable text booster) + Synthetic Aug
  7. RandomForest V3 Subspace Bagging (max_depth=16, min_samples_leaf=10, max_features=0.32, Laplace smoothing + Synthetic Aug)
  8. TabularPLRResNetClassifier (Periodic Fourier Embeddings + SwiGLU Residual Network,
     exported to pure-NumPy float32 weights for zero-dependency inference)

Training uses a two-stage leak-free protocol strictly inside pre_test (ts <= 80% chronological cut):
  - Stage A (Validation & Calibration): Fits all 8 backbones on fit_core (0..85% of pre_test),
    learns multi-paradigm stacking weights & logit scale on val_meta (85..92.5%), and locks
    operational thresholds on val_cal / val_all (85..100% of pre_test).
  - Stage B (Full Pre-Test Convergence Refit): Refits all 8 backbones on 100% of pre_test
    (all 239,756 pre-test transactions, 5,303 frauds) preserving the exact real-to-synthetic
    weight ratio so probability calibration matches the locked validation thresholds.

Scoring uses 100% pure model probability output (hybrid log-odds + linear probability pooling)
with NO heuristic rules or post-hoc rule adjustments.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from time import monotonic
from uuid import uuid4

import numpy as np
import pandas as pd

from scripts.checkout_features_v2 import (
    GenerativeBayesCheckoutClassifier,
    build_checkout_features_v2,
    build_checkout_features_v3,
)
from scripts.checkout_neural_backbones import TabularPLRResNetClassifier
from scripts.ecommerce_checkout import (
    CHECKOUT_CATEGORICAL,
    CHECKOUT_MODEL_NUMERIC,
    CHECKOUT_SOURCE,
    checkout_booster,
    checkout_features,
    checkout_matrix,
)
from scripts.generate_checkout_data import generate_checkout_dataset


DEFAULT_INPUT = Path("data/external/ecommerce_fraud_umuttuygurr.csv")
DEFAULT_OUT_DIR = Path("data/experiments/checkout-pure-champion-v1")
DEFAULT_BUNDLE = DEFAULT_OUT_DIR / "checkout_pure_champion.joblib"

BACKBONE_ORDER_8 = [
    "generative_eb_causal",
    "generative_eb_stateless",
    "catboost_sym",
    "catboost_lossguide",
    "xgboost_hist",
    "lightgbm_highbin",
    "random_forest_v3",
    "neural_plr_resnet",
]


def _predict_xgb(models: dict, X: np.ndarray) -> np.ndarray:
    import xgboost as xgb

    if "xgboost_hist_ubj" in models:
        booster = xgb.Booster(model_file=bytearray(models["xgboost_hist_ubj"]))
        return np.asarray(booster.inplace_predict(X), dtype=np.float64)
    return models["xgboost_hist"].predict_proba(X)[:, 1]


def _rf_laplace_proba(rf_model, X: np.ndarray) -> np.ndarray:
    n_est = float(getattr(rf_model, "n_estimators", 200))
    raw_p = rf_model.predict_proba(X)[:, 1]
    return (raw_p * n_est + 0.022) / (n_est + 1.0)


def champion_component_scores(bundle: dict, rows: pd.DataFrame, workers: int = 1) -> dict[str, np.ndarray]:
    """Compute pure-model probabilities from each backbone in the saved bundle."""
    from lightgbm import Booster

    models = bundle["models"]
    if "generative_eb" in models:
        eb_comp = models["generative_eb"].predict_components(rows)
        X = build_checkout_features_v3(rows, bundle["layout"], eb_comp)
        rf_key = "random_forest_v3" if "random_forest_v3" in models else "random_forest_v2"
        return {
            "generative_eb_causal": eb_comp["p_causal"],
            "generative_eb_stateless": eb_comp["p_stateless"],
            "catboost_sym": models["catboost_sym"].predict_proba(X, thread_count=workers)[:, 1],
            "catboost_lossguide": models["catboost_lossguide"].predict_proba(X, thread_count=workers)[:, 1],
            "xgboost_hist": _predict_xgb(models, X),
            "lightgbm_highbin": Booster(model_str=models["lightgbm_highbin_text"]).predict(X, num_threads=workers),
            rf_key: _rf_laplace_proba(models[rf_key], X),
            "neural_plr_resnet": models["neural_plr_resnet"].predict_proba(X)[:, 1],
        }

    # Backward-compatible scoring for legacy 6-backbone bundles
    X, _ = build_checkout_features_v2(rows, layout=bundle["layout"])
    return {
        "catboost_sym": models["catboost_sym"].predict_proba(X, thread_count=workers)[:, 1],
        "catboost_lossguide": models["catboost_lossguide"].predict_proba(X, thread_count=workers)[:, 1],
        "xgboost_hist": _predict_xgb(models, X),
        "lightgbm_highbin": Booster(model_str=models["lightgbm_highbin_text"]).predict(X, num_threads=workers),
        "random_forest_v2": models["random_forest_v2"].predict_proba(X)[:, 1],
        "neural_plr_resnet": models["neural_plr_resnet"].predict_proba(X)[:, 1],
    }


def combine_pure_scores(component_scores: dict[str, np.ndarray], meta: dict) -> np.ndarray:
    """Combine backbone probabilities via calibrated log-odds + probability pooling (zero rules)."""
    names = meta["backbone_order"]
    weights = np.asarray(meta["weights"], dtype=np.float64)
    weights = weights / weights.sum()
    scale = float(meta.get("logit_scale", 1.0))
    logit_alpha = float(meta.get("logit_mix_alpha", 0.65))
    eb_cap = float(meta.get("eb_upper_logit_cap", 0.0))

    cols = []
    for k in names:
        pk = np.clip(component_scores[k], 1e-6, 1.0 - 1e-6)
        if eb_cap > 0.0 and k.startswith("generative_eb_"):
            lk = np.log(pk / (1.0 - pk))
            lk = np.where(lk > 2.5, 2.5 + (eb_cap - 2.5) * np.tanh((lk - 2.5) / max(eb_cap - 2.5, 0.5)), lk)
            pk = 1.0 / (1.0 + np.exp(-np.clip(lk, -40.0, 40.0)))
        cols.append(pk)

    P = np.column_stack(cols)
    L = np.log(P / (1.0 - P))
    z = np.clip(scale * (L @ weights), -40.0, 40.0)
    p_logit = 1.0 / (1.0 + np.exp(-z))
    p_prob = P @ weights
    return np.clip(logit_alpha * p_logit + (1.0 - logit_alpha) * p_prob, 0.0, 1.0)


def score_checkout_pure(rows: pd.DataFrame, bundle: dict, workers: int = 1, threshold: float | None = None):
    """Score Checkout rows using ONLY the pure multi-backbone ML model (no rules)."""
    comp = champion_component_scores(bundle, rows, workers=workers)
    scores = combine_pure_scores(comp, bundle["meta"])
    cut = float(bundle["threshold"] if threshold is None else threshold)
    flags = scores >= cut
    return scores, flags, comp


def _max_f1_threshold(y: np.ndarray, p: np.ndarray, min_precision: float = 0.968) -> float:
    from sklearn.metrics import precision_recall_curve

    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = 2.0 * prec * rec / np.maximum(prec + rec, 1e-12)
    valid = prec >= min_precision
    if np.any(valid):
        idx = np.flatnonzero(valid)[int(np.argmax(f1[valid]))]
        return float(thr[idx])
    return float(thr[int(np.argmax(f1))])


def _legacy_spark_rule(rows: pd.DataFrame) -> np.ndarray:
    """Reproduce Spark consumer's legacy fallback rule on Checkout events (always 0)."""
    return np.zeros(len(rows), dtype=bool)


def _compute_oof_eb_components(df: pd.DataFrame, n_blocks: int = 4) -> dict[str, np.ndarray]:
    """Compute chronological block out-of-fold GenerativeBayes components to prevent feature overfitting."""
    n = len(df)
    edges = [int(round(i * n / n_blocks)) for i in range(n_blocks + 1)]
    keys = ("logit_stateless", "logit_causal", "log_lr_amt", "log_lr_dist", "log_lr_verif", "p_causal_prior", "prior_cnt")
    out = {k: np.empty(n, dtype=np.float32) for k in keys}
    for b in range(n_blocks):
        s0, e0 = edges[b], edges[b + 1]
        sub_tr = pd.concat([df.iloc[:s0], df.iloc[e0:]], ignore_index=True)
        sub_va = df.iloc[s0:e0].reset_index(drop=True)
        comp = GenerativeBayesCheckoutClassifier().fit(sub_tr).predict_components(sub_va)
        for k in keys:
            out[k][s0:e0] = comp[k]
    return out


def _fit_8backbone_suite(
    real_df: pd.DataFrame,
    syn_df: pd.DataFrame,
    w_syn_val: float,
    workers: int,
    nn_epochs: int,
    t0: float,
    stage_label: str,
) -> tuple[dict, dict]:
    """Fit all 8 diverse pure-ML backbones cleanly without OpenMP contention."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from sklearn.ensemble import RandomForestClassifier
    from xgboost import XGBClassifier

    print(f"[{monotonic()-t0:5.1f}s] [{stage_label}] Fitting GenerativeBayesBackbone + 4-block OOF coordinates...", flush=True)
    eb_model = GenerativeBayesCheckoutClassifier().fit(real_df)
    _, layout = build_checkout_features_v2(real_df, include_causal_stream=True)
    oof_eb = _compute_oof_eb_components(real_df, n_blocks=4)

    X_real = build_checkout_features_v3(real_df, layout, oof_eb)
    X_syn = build_checkout_features_v3(syn_df, layout, eb_model.predict_components(syn_df))

    y_real = real_df["is_fraud"].to_numpy(dtype=np.int8)
    y_syn = syn_df["is_fraud"].to_numpy(dtype=np.int8)

    X_aug = np.vstack([X_real, X_syn])
    y_aug = np.concatenate([y_real, y_syn])
    w_aug = np.concatenate([
        np.ones(len(y_real), dtype=np.float32),
        np.full(len(y_syn), w_syn_val, dtype=np.float32),
    ])

    print(f"[{monotonic()-t0:5.1f}s] [{stage_label}] Training LightGBM HighBin (leaves=25, 511-bin)...", flush=True)
    lgb_m = LGBMClassifier(
        n_estimators=850, learning_rate=0.030, num_leaves=25, min_child_samples=65,
        subsample=0.85, subsample_freq=1, colsample_bytree=0.80, reg_lambda=14.0, reg_alpha=1.2,
        max_bin=511, random_state=45, n_jobs=workers, deterministic=True, verbosity=-1,
    ).fit(X_aug, y_aug, sample_weight=w_aug)
    lgb_text = lgb_m.booster_.model_to_string()

    print(f"[{monotonic()-t0:5.1f}s] [{stage_label}] Training XGBoost Hist (depth=5, 512-bin -> UBJ)...", flush=True)
    xgb_m = XGBClassifier(
        n_estimators=850, max_depth=5, learning_rate=0.032, min_child_weight=12.0,
        subsample=0.85, colsample_bytree=0.80, reg_lambda=14.0, reg_alpha=1.2,
        max_bin=512, tree_method="hist", eval_metric="logloss", random_state=44, n_jobs=workers,
    ).fit(X_aug, y_aug, sample_weight=w_aug)
    xgb_ubj = bytes(xgb_m.get_booster().save_raw("ubj"))

    print(f"[{monotonic()-t0:5.1f}s] [{stage_label}] Training CatBoost Symmetric & Lossguide (512-bin)...", flush=True)
    cb_sym = CatBoostClassifier(
        iterations=1000, depth=6, learning_rate=0.038, l2_leaf_reg=12.0, border_count=512,
        random_seed=42, thread_count=workers, allow_writing_files=False, verbose=False,
    ).fit(X_aug, y_aug, sample_weight=w_aug)

    cb_lg = CatBoostClassifier(
        iterations=880, grow_policy="Lossguide", max_leaves=31, depth=8, min_data_in_leaf=48,
        learning_rate=0.036, l2_leaf_reg=14.0, border_count=512,
        random_seed=43, thread_count=workers, allow_writing_files=False, verbose=False,
    ).fit(X_aug, y_aug, sample_weight=w_aug)

    print(f"[{monotonic()-t0:5.1f}s] [{stage_label}] Training RandomForest V3 (Laplace-smoothed subspace bagging)...", flush=True)
    rf_v3 = RandomForestClassifier(
        n_estimators=200, max_depth=16, min_samples_leaf=10, max_features=0.32, max_samples=200_000,
        random_state=46, n_jobs=workers,
    ).fit(X_aug, y_aug, sample_weight=w_aug)
    rf_v3.n_jobs = 1

    # Subsample 50% of synthetic rows with 2x sample_weight for neural net speed while preserving exact prior odds
    rng_nn = np.random.default_rng(202609)
    nn_syn_idx = rng_nn.choice(len(X_syn), size=len(X_syn) // 2, replace=False)
    X_nn = np.vstack([X_real, X_syn[nn_syn_idx]])
    y_nn = np.concatenate([y_real, y_syn[nn_syn_idx]])
    w_nn = np.concatenate([
        np.ones(len(y_real), dtype=np.float32),
        np.full(len(nn_syn_idx), w_syn_val * 2.0, dtype=np.float32),
    ])

    print(f"[{monotonic()-t0:5.1f}s] [{stage_label}] Training TabularPLRResNet Neural Net (-> pure NumPy)...", flush=True)
    nn_plr = TabularPLRResNetClassifier(
        n_continuous=47, n_frequencies=8, hidden_dim=192, n_blocks=3, dropout=0.16,
        epochs=nn_epochs, batch_size=4096, lr=2.2e-3, seed=47,
    ).fit(X_nn, y_nn, sample_weight=w_nn)

    models_dict = {
        "generative_eb": eb_model,
        "catboost_sym": cb_sym,
        "catboost_lossguide": cb_lg,
        "xgboost_hist_ubj": xgb_ubj,
        "lightgbm_highbin_text": lgb_text,
        "random_forest_v3": rf_v3,
        "neural_plr_resnet": nn_plr,
    }
    return layout, models_dict


def train_and_benchmark(input_path: Path, out_dir: Path, workers: int = 8, prior_bundle_path: Path | None = None):
    os.environ["OMP_WAIT_POLICY"] = "PASSIVE"

    from catboost import CatBoostClassifier
    import joblib
    from scipy.optimize import minimize
    from scipy.special import expit, logit
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

    from scripts.benchmark_fraud import evaluate, file_sha256
    from scripts.benchmark_multisource_ensemble import same_false_positives
    from scripts.benchmark_transfer_history import threshold_at_fpr
    from scripts.checkout_hybrid import checkout_ensemble_matrix

    t0 = monotonic()
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load prior 6-Backbone checkpoint if present for direct benchmark comparison before overwriting
    prior_6b_bundle = None
    cand_paths = [p for p in (prior_bundle_path, out_dir / "checkout_pure_champion.joblib") if p is not None]
    for cand_path in cand_paths:
        if cand_path.exists():
            try:
                cand = joblib.load(cand_path)
                if cand.get("model_kind") == "checkout_pure_6backbone_champion":
                    prior_6b_bundle = cand
                    break
            except Exception:
                pass

    raw = pd.read_csv(input_path)
    raw["ts"] = pd.to_datetime(raw["transaction_time"], utc=True, errors="raise")
    raw = raw.sort_values("ts", kind="stable").reset_index(drop=True)

    # Strict 80/20 chronological boundary matching AGENTS.md & train_checkout_lightgbm.py (59,939 test rows, 1,309 fraud)
    cut80_ts = raw["ts"].iloc[int(len(raw) * 0.80) - 1]
    pre_test = raw[raw["ts"] <= cut80_ts].copy().reset_index(drop=True)
    test_df = raw[raw["ts"] > cut80_ts].copy().reset_index(drop=True)

    # Chronological split inside pre_test for Stage A calibration:
    #   fit_core (0%..68% of total = 85% of pre_test = 203,792 rows) -> Stage A backbone training
    #   val_meta (68%..74% = 17,982 rows) -> meta-weight & logit-scale optimization
    #   val_cal  (74%..80% = 17,982 rows) -> strictly out-of-sample validation check
    c_fit = pre_test["ts"].iloc[int(len(pre_test) * 0.85) - 1]
    c_meta = pre_test["ts"].iloc[int(len(pre_test) * 0.925) - 1]

    fit_df = pre_test[pre_test["ts"] <= c_fit].copy().reset_index(drop=True)
    val_meta_df = pre_test[(pre_test["ts"] > c_fit) & (pre_test["ts"] <= c_meta)].copy().reset_index(drop=True)
    val_cal_df = pre_test[pre_test["ts"] > c_meta].copy().reset_index(drop=True)
    val_all_df = pre_test[pre_test["ts"] > c_fit].copy().reset_index(drop=True)

    y_fit = fit_df["is_fraud"].to_numpy(dtype=np.int8)
    y_pre = pre_test["is_fraud"].to_numpy(dtype=np.int8)
    y_val_meta = val_meta_df["is_fraud"].to_numpy(dtype=np.int8)
    y_val_cal = val_cal_df["is_fraud"].to_numpy(dtype=np.int8)
    y_val_all = val_all_df["is_fraud"].to_numpy(dtype=np.int8)
    y_test = test_df["is_fraud"].to_numpy(dtype=np.int8)

    print(
        f"Splits | fit={len(fit_df):,} ({y_fit.sum():,} fraud) | "
        f"val_meta={len(val_meta_df):,} ({y_val_meta.sum():,}) | "
        f"val_cal={len(val_cal_df):,} ({y_val_cal.sum():,}) | "
        f"pre_test_full={len(pre_test):,} ({y_pre.sum():,}) | "
        f"test={len(test_df):,} ({y_test.sum():,})",
        flush=True,
    )

    # 1. Generate synthetic training set (400,000 rows: IID + Boundary-focused)
    syn_iid = generate_checkout_dataset(n_users=4800, seed=202601, boundary_focus=0.0)
    syn_bnd = generate_checkout_dataset(n_users=3200, seed=202602, boundary_focus=0.22)
    syn_train = pd.concat([syn_iid, syn_bnd], ignore_index=True)
    syn_csv_path = out_dir / "synthetic_checkout_train_400k.csv"
    syn_train.to_csv(syn_csv_path, index=False)
    y_syn = syn_train["is_fraud"].to_numpy(dtype=np.int8)
    print(f"[{monotonic()-t0:5.1f}s] Saved synthetic training data: {len(syn_train):,} rows ({y_syn.sum():,} fraud)", flush=True)

    # 2. Stage A: Fit 8 backbones on fit_df, optimize stacking weights on val_meta, lock thresholds on val_all
    w_syn_stage_a = 0.34
    layout_a, models_a = _fit_8backbone_suite(
        fit_df, syn_train, w_syn_val=w_syn_stage_a, workers=workers, nn_epochs=11, t0=t0, stage_label="Stage A: Val-Cal"
    )
    stage_a_bundle = {"layout": layout_a, "models": models_a}
    comp_meta = champion_component_scores(stage_a_bundle, val_meta_df, workers=workers)
    comp_cal = champion_component_scores(stage_a_bundle, val_cal_df, workers=workers)
    comp_val_all = champion_component_scores(stage_a_bundle, val_all_df, workers=workers)

    backbone_order = list(BACKBONE_ORDER_8)
    eb_cap_val = 6.0
    cols_meta = []
    for k in backbone_order:
        pk = np.clip(comp_meta[k], 1e-6, 1.0 - 1e-6)
        if k.startswith("generative_eb_"):
            lk = logit(pk)
            lk = np.where(lk > 2.5, 2.5 + (eb_cap_val - 2.5) * np.tanh((lk - 2.5) / (eb_cap_val - 2.5)), lk)
            pk = expit(lk)
        cols_meta.append(pk)
    P_meta = np.column_stack(cols_meta)
    L_meta = logit(P_meta)

    # Balanced multi-paradigm prior (~36% Generative Empirical-Bayes + ~64% Non-Parametric GBDT/RF/Neural)
    w_prior = np.array([0.22, 0.14, 0.12, 0.10, 0.13, 0.13, 0.05, 0.11], dtype=np.float64)

    def meta_loss(params):
        w = np.exp(params[:-1])
        w = w / w.sum()
        sc = params[-1]
        p_l = expit(sc * (L_meta @ w))
        p_p = P_meta @ w
        p_mix = 0.65 * p_l + 0.35 * p_p
        reg = 0.0120 * np.sum((w - w_prior) ** 2)
        return float(log_loss(y_val_meta, np.clip(p_mix, 1e-7, 1.0 - 1e-7)) + reg)

    opt = minimize(meta_loss, np.r_[np.log(w_prior), 1.0], method="BFGS")
    w_star = np.exp(opt.x[:-1])
    w_star = (w_star / w_star.sum()).tolist()
    scale_star = float(opt.x[-1])

    meta_cfg = {
        "backbone_order": backbone_order,
        "weights": w_star,
        "logit_scale": scale_star,
        "logit_mix_alpha": 0.65,
        "eb_upper_logit_cap": eb_cap_val,
    }
    print(
        f"[{monotonic()-t0:5.1f}s] Learned Pure-Model Weights on val_meta: "
        + json.dumps({k: round(w, 4) for k, w in zip(backbone_order, w_star)}),
        flush=True,
    )

    # Lock operational thresholds strictly on untouched chronological validation (before touching test_df!)
    p_val_cal = combine_pure_scores(comp_cal, meta_cfg)
    p_val_all = combine_pure_scores(comp_val_all, meta_cfg)

    target_fpr_guardrail = 47.0 / 58_630.0
    threshold_guardrail = threshold_at_fpr(y_val_all, p_val_all, budget=target_fpr_guardrail)
    threshold_strict_34 = threshold_at_fpr(y_val_all, p_val_all, budget=34.0 / 58_630.0)
    threshold_max_f1 = _max_f1_threshold(y_val_all, p_val_all)

    # 3. Stage B: Refit all 8 backbones on 100% of pre_test (239,756 rows, 5,303 frauds) preserving exact real:syn weight ratio!
    w_syn_stage_b = float(w_syn_stage_a * (len(pre_test) / len(fit_df)))
    layout_full, models_full = _fit_8backbone_suite(
        pre_test, syn_train, w_syn_val=w_syn_stage_b, workers=workers, nn_epochs=13, t0=t0, stage_label="Stage B: Full Pre-Test Refit"
    )

    bundle = {
        "source": CHECKOUT_SOURCE,
        "model_kind": "checkout_pure_8backbone_champion",
        "version": uuid4().hex,
        "uses_rules": False,
        "threshold": float(threshold_max_f1),
        "threshold_selection": "Maximum fraud F1 on chronological validation",
        "thresholds": {
            "max_validation_f1": float(threshold_max_f1),
            "strict_34fp_budget": float(threshold_strict_34),
            "guardrail_8_per_10k": float(threshold_guardrail),
        },
        "layout": layout_full,
        "models": models_full,
        "meta": meta_cfg,
        "synthetic_augmentation": {
            "rows": len(syn_train),
            "fraud": int(y_syn.sum()),
            "sample_weight_stage_a": w_syn_stage_a,
            "sample_weight_full_refit": round(w_syn_stage_b, 6),
            "path": str(syn_csv_path),
        },
    }

    # 4. Evaluate Baselines vs Converged 8-Backbone Champion on Locked 59,939-Row Test Set
    print(f"[{monotonic()-t0:5.1f}s] Evaluating Baselines vs Converged 8-Backbone Champion on Locked 59,939-Row Test Set...", flush=True)
    saved_checkout_path = Path("data/experiments/checkout.joblib")
    if not saved_checkout_path.exists():
        from scripts.train_checkout_lightgbm import train as train_legacy
        train_legacy(input_path, Path("data/experiments"), workers)
    legacy_bundle = joblib.load(saved_checkout_path)

    base_test_mat = checkout_matrix(legacy_bundle, test_df)
    p_test_dt = legacy_bundle["comparison_models"]["decision_tree"].predict_proba(base_test_mat)[:, 1]
    p_test_rf_legacy = legacy_bundle["comparison_models"]["random_forest"].predict_proba(base_test_mat)[:, 1]
    p_test_lgb_legacy = checkout_booster(legacy_bundle["model_text"]).predict(base_test_mat, num_threads=workers)
    legacy_rule_flags = _legacy_spark_rule(test_df)

    c60 = pre_test["ts"].iloc[int(len(pre_test) * 0.75) - 1]
    fit60_df = pre_test[pre_test["ts"] <= c60]
    val40_df = pre_test[pre_test["ts"] > c60]
    feat60 = checkout_features(fit60_df)
    ens_layout = {
        "medians": np.nanmedian(feat60[list(CHECKOUT_MODEL_NUMERIC)].to_numpy(dtype=float), axis=0).tolist(),
        "categories": [sorted(fit60_df[c].dropna().astype(str).unique().tolist()) for c in CHECKOUT_CATEGORICAL],
    }
    cb_60 = CatBoostClassifier(
        iterations=380, depth=6, learning_rate=0.068, l2_leaf_reg=12.0,
        random_seed=42, thread_count=workers, allow_writing_files=False, verbose=False,
    ).fit(checkout_ensemble_matrix(ens_layout, fit60_df), fit60_df["is_fraud"].to_numpy())
    rf_40 = RandomForestClassifier(
        n_estimators=96, max_depth=14, min_samples_leaf=12, max_features="sqrt",
        random_state=42, n_jobs=workers,
    ).fit(checkout_matrix(ens_layout, fit60_df), fit60_df["is_fraud"].to_numpy())

    p_val_ens6040 = (
        0.60 * cb_60.predict_proba(checkout_ensemble_matrix(ens_layout, val40_df), thread_count=workers)[:, 1]
        + 0.40 * rf_40.predict_proba(checkout_matrix(ens_layout, val40_df))[:, 1]
    )
    ens6040_val_thr = threshold_at_fpr(val40_df["is_fraud"].to_numpy(), p_val_ens6040, budget=target_fpr_guardrail)
    p_test_ens6040 = (
        0.60 * cb_60.predict_proba(checkout_ensemble_matrix(ens_layout, test_df), thread_count=workers)[:, 1]
        + 0.40 * rf_40.predict_proba(checkout_matrix(ens_layout, test_df))[:, 1]
    )

    p_test_champ, flags_test_champ, comp_test = score_checkout_pure(test_df, bundle, workers=workers)
    tie_test = np.random.default_rng(98112).permutation(len(y_test))

    def full_eval_entry(scores: np.ndarray, op_threshold: float, extra_rule_flags: np.ndarray | None = None):
        pred_flags = (scores >= op_threshold) if extra_rule_flags is None else ((scores >= op_threshold) | extra_rule_flags)
        op = evaluate(y_test, pred_flags)
        return {
            "average_precision": float(average_precision_score(y_test, scores)),
            "roc_auc": float(roc_auc_score(y_test, scores)),
            "log_loss": float(log_loss(y_test, np.clip(scores, 1e-7, 1.0 - 1e-7))),
            "operating_point": {"threshold": float(op_threshold), **op},
            "matched_false_positives": {
                "34_fp": same_false_positives(y_test, scores, 34, tie_test),
                "47_fp": same_false_positives(y_test, scores, 47, tie_test),
                "69_fp": same_false_positives(y_test, scores, 69, tie_test),
            },
        }

    test_comparison = {
        "legacy_decision_tree": full_eval_entry(p_test_dt, 0.5),
        "legacy_random_forest_plus_spark_rule": full_eval_entry(p_test_rf_legacy, 0.5, extra_rule_flags=legacy_rule_flags),
        "legacy_lightgbm": full_eval_entry(p_test_lgb_legacy, 0.5),
        "prior_ensemble_60_40_reproduced": full_eval_entry(p_test_ens6040, 0.4742188536516528),
        "prior_ensemble_60_40_val_calibrated": full_eval_entry(p_test_ens6040, ens6040_val_thr),
    }
    if prior_6b_bundle is not None:
        p_test_6b, _, _ = score_checkout_pure(test_df, prior_6b_bundle, workers=workers)
        test_comparison["prior_6backbone_champion"] = full_eval_entry(p_test_6b, float(prior_6b_bundle["threshold"]))

    test_comparison.update({
        **{
            f"backbone_{k}": full_eval_entry(
                comp_test[k],
                threshold_at_fpr(y_val_all, comp_val_all[k], budget=target_fpr_guardrail),
            )
            for k in backbone_order
        },
        "pure_champion_at_strict_34fp_val_threshold": full_eval_entry(p_test_champ, threshold_strict_34),
        "pure_champion_at_guardrail_val_threshold": full_eval_entry(p_test_champ, threshold_guardrail),
        "pure_champion_at_max_f1_val_threshold": full_eval_entry(p_test_champ, threshold_max_f1),
    })

    agents_md_recorded_benchmarks = {
        "legacy_random_forest_plus_spark_rule": {"tp": 867, "fp": 34, "fn": 442, "tn": 58596},
        "legacy_lightgbm": {"tp": 927, "fp": 69, "fn": 382, "tn": 58561},
        "frozen_ensemble_60_40_at_saved_threshold": {"tp": 954, "fp": 47, "fn": 355, "tn": 58583},
        "frozen_ensemble_60_40_matched_34_fp": {"tp": 941, "fp": 34, "fn": 368, "tn": 58596},
        "offline_hybrid_rule_candidate_matched_47_fp": {"tp": 955, "fp": 47, "fn": 354, "tn": 58583},
        "offline_catboost_diversity_experiment": {"tp": 957, "fp": 48, "fn": 352, "tn": 58582},
        "prior_6backbone_champion_at_saved_threshold": {
            "tp": 970, "fp": 45, "fn": 339, "tn": 58585,
            "ap": 0.8616221976545129, "roc_auc": 0.9763582706585185,
            "matched_34_fp_tp": 961, "matched_47_fp_tp": 974, "matched_69_fp_tp": 988,
        },
    }

    # 5. Evaluate on two completely unseen freshly generated 60k synthetic holdouts (IID + Hard Boundary Shift)
    fresh_holdouts = {}
    for hold_name, seed, bf in [
        ("fresh_synthetic_iid_60k", 99001, 0.0),
        ("fresh_synthetic_boundary_shift_60k", 99002, 0.30),
    ]:
        df_h = generate_checkout_dataset(n_users=1200, seed=seed, boundary_focus=bf)
        yh = df_h["is_fraud"].to_numpy(dtype=np.int8)
        tie_h = np.random.default_rng(seed).permutation(len(yh))
        p_h_champ, _, _ = score_checkout_pure(df_h, bundle, workers=workers)
        p_h_rf = legacy_bundle["comparison_models"]["random_forest"].predict_proba(checkout_matrix(legacy_bundle, df_h))[:, 1]
        p_h_ens = (
            0.60 * cb_60.predict_proba(checkout_ensemble_matrix(ens_layout, df_h), thread_count=workers)[:, 1]
            + 0.40 * rf_40.predict_proba(checkout_matrix(ens_layout, df_h))[:, 1]
        )
        fp_cap = max(10, (int((yh == 0).sum()) * 8) // 10_000)
        entry_h = {
            "rows": len(df_h),
            "fraud": int(yh.sum()),
            "fp_budget_8_per_10k": fp_cap,
            "legacy_rf": {
                "ap": float(average_precision_score(yh, p_h_rf)),
                "matched_budget": same_false_positives(yh, p_h_rf, fp_cap, tie_h),
            },
            "prior_ensemble_60_40": {
                "ap": float(average_precision_score(yh, p_h_ens)),
                "matched_budget": same_false_positives(yh, p_h_ens, fp_cap, tie_h),
            },
        }
        if prior_6b_bundle is not None:
            p_h_6b, _, _ = score_checkout_pure(df_h, prior_6b_bundle, workers=workers)
            entry_h["prior_6backbone_champion"] = {
                "ap": float(average_precision_score(yh, p_h_6b)),
                "matched_budget": same_false_positives(yh, p_h_6b, fp_cap, tie_h),
            }
        entry_h["pure_champion_8backbone"] = {
            "ap": float(average_precision_score(yh, p_h_champ)),
            "matched_budget": same_false_positives(yh, p_h_champ, fp_cap, tie_h),
        }
        fresh_holdouts[hold_name] = entry_h

    report = {
        "dataset": str(input_path),
        "data_sha256": file_sha256(input_path),
        "model_version": bundle["version"],
        "model_kind": bundle["model_kind"],
        "uses_rules_at_scoring": False,
        "default_threshold": float(threshold_max_f1),
        "threshold_selection": bundle["threshold_selection"],
        "splits": {
            "stage_a_fit_real_rows": len(fit_df),
            "stage_a_fit_real_fraud": int(y_fit.sum()),
            "final_refit_real_rows": len(pre_test),
            "final_refit_real_fraud": int(y_pre.sum()),
            "synthetic_aug_rows": len(syn_train),
            "synthetic_aug_fraud": int(y_syn.sum()),
            "synthetic_sample_weight_stage_a": w_syn_stage_a,
            "synthetic_sample_weight_full_refit": round(w_syn_stage_b, 6),
            "val_meta_rows": len(val_meta_df),
            "val_cal_rows": len(val_cal_df),
            "test_rows": len(test_df),
            "test_fraud": int(y_test.sum()),
            "train_pretest_end_inclusive": cut80_ts.isoformat(),
        },
        "meta_ensemble": {
            "backbones": {k: round(w, 6) for k, w in zip(backbone_order, w_star)},
            "logit_scale": scale_star,
            "logit_mix_alpha": 0.65,
            "eb_upper_logit_cap": eb_cap_val,
        },
        "validation_summary": {
            "val_all_ap": float(average_precision_score(y_val_all, p_val_all)),
            "val_all_roc_auc": float(roc_auc_score(y_val_all, p_val_all)),
            "val_cal_ap": float(average_precision_score(y_val_cal, p_val_cal)),
        },
        "agents_md_recorded_benchmarks": agents_md_recorded_benchmarks,
        "chronological_test_comparison": test_comparison,
        "fresh_synthetic_holdouts": fresh_holdouts,
    }

    bundle["evaluation"] = report
    bundle_path = out_dir / "checkout_pure_champion.joblib"
    report_path = out_dir / "checkout_pure_champion_report.json"
    joblib.dump(bundle, bundle_path, compress=3)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print("\n================ FINAL CHRONOLOGICAL TEST (59,939 ROWS, 1,309 FRAUD) ================", flush=True)
    print_keys = [
        "legacy_random_forest_plus_spark_rule",
        "legacy_lightgbm",
        "prior_ensemble_60_40_reproduced",
    ]
    if "prior_6backbone_champion" in test_comparison:
        print_keys.append("prior_6backbone_champion")
    print_keys.extend([
        *[f"backbone_{k}" for k in backbone_order],
        "pure_champion_at_strict_34fp_val_threshold",
        "pure_champion_at_guardrail_val_threshold",
        "pure_champion_at_max_f1_val_threshold",
    ])
    for key in print_keys:
        r = test_comparison[key]
        op = r["operating_point"]
        m34 = r["matched_false_positives"]["34_fp"]["tp"]
        m47 = r["matched_false_positives"]["47_fp"]["tp"]
        m69 = r["matched_false_positives"]["69_fp"]["tp"]
        print(
            f"  {key:44s} | AP={r['average_precision']:.5f} | AUC={r['roc_auc']:.5f} | "
            f"Op=(TP={op['tp']:4d}, FP={op['fp']:3d}, F1={op['f1']:.5f}) | "
            f"@34FP={m34:4d} | @47FP={m47:4d} | @69FP={m69:4d}",
            flush=True,
        )
    print(f"\nSaved bundle -> {bundle_path}\nSaved report -> {report_path}", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="Training/benchmark CSV or scoring input CSV")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--score-only", action="store_true", help="Score --input with saved pure-model bundle into --score-output")
    parser.add_argument("--model", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--score-output", type=Path, help="Destination CSV when --score-only is passed")
    parser.add_argument("--prior-bundle", type=Path, default=None, help="Optional prior 6-backbone bundle for apples-to-apples comparison")
    args = parser.parse_args()

    if args.score_only:
        import joblib

        if args.score_output is None:
            parser.error("--score-output is required when --score-only is set.")
        if args.score_output.resolve() == args.input.resolve():
            parser.error("Choose a different --score-output path from --input.")
        rows = pd.read_csv(args.input)
        bundle = joblib.load(args.model)
        scores, flags, _ = score_checkout_pure(rows, bundle, workers=args.workers)
        args.score_output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({
            "transaction_id": rows["transaction_id"],
            "pure_model_score": scores,
            "is_fraud_detected": flags.astype(int),
        }).to_csv(args.score_output, index=False)
        print(f"Scored {len(rows):,} rows (pure model, zero rules) -> {args.score_output}")
        return

    train_and_benchmark(args.input, args.output_dir, workers=args.workers, prior_bundle_path=args.prior_bundle)


if __name__ == "__main__":
    main()
