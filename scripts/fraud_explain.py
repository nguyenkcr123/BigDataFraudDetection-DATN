"""Explain a recorded Random Forest score using its exact model version."""

from collections import defaultdict
import logging
from pathlib import Path
import re

import joblib
import numpy as np
import pandas as pd

from scripts.fraud_features import CATEGORICAL, FEATURE_INPUTS, features

logger = logging.getLogger(__name__)


class ExplanationUnavailable(Exception):
    """The saved prediction cannot be safely reproduced."""


def model_paths(directory, source, version):
    if source in {"api", "synthetic"}:
        source = "paysim"
    if source not in CATEGORICAL or not isinstance(version, str) or not re.fullmatch(r"[0-9a-f]{32}", version):
        return ()
    directory = Path(directory)
    return (directory / "model_versions" / source / f"{version}.joblib", directory / f"{source}.joblib")


def load_explainer(path, version):
    from shap import TreeExplainer

    try:
        bundle = joblib.load(path)
        if bundle.get("version") != version:
            return None
        return bundle, TreeExplainer(bundle["random_forest"], feature_perturbation="tree_path_dependent")
    except (OSError, ValueError, KeyError, ImportError):
        logger.warning("Unable to read the recorded model version", exc_info=True)
        return None


def explain_score(bundle, explainer, values, recorded_score):
    profile = bundle.get("feature_profile", bundle["source"])
    inputs = {name: values.get(name) for name in FEATURE_INPUTS[profile]}
    if any(pd.isna(value) for value in inputs.values()):
        raise ExplanationUnavailable("Thiếu dữ liệu đầu vào đã lưu cho giao dịch này.")
    preprocessing = bundle["preprocessing"]
    matrix = preprocessing.transform(features(pd.DataFrame([inputs]), profile))
    result = explainer(matrix, check_additivity=False)
    base = float(result.base_values[0, 1])
    contributions = result.values[0, :, 1]
    if not np.isclose(base + contributions.sum(), recorded_score, rtol=0, atol=1e-6):
        raise ExplanationUnavailable("Điểm tái tạo lệch điểm đã lưu. Chọn giao dịch khác để xem giải thích.")
    grouped = defaultdict(float)
    for name, value in zip(preprocessing.get_feature_names_out(), contributions):
        transformer, feature = name.split("__", 1)
        if transformer == "categorical":
            feature = next(name for name in CATEGORICAL[bundle["source"]] if feature.startswith(name + "_"))
        grouped[feature] += float(value)
    return base, sorted(grouped.items(), key=lambda pair: abs(pair[1]), reverse=True)
