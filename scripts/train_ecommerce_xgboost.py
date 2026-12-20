"""Fit an Ecommerce challenger and compare daily review queues on the chronological test split."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import joblib
import pandas as pd
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

from scripts.benchmark_fraud import load_splits
from scripts.fraud_features import features


def train(data=Path("data/Fraud_Data.csv"), directory=Path("data/experiments")):
    reference = joblib.load(directory / "ecommerce.joblib")
    metadata = json.loads((directory / "ecommerce_metrics.json").read_text(encoding="utf-8-sig"))
    groups, label, split = load_splits("ecommerce", data, None, None)
    if metadata["model_version"] != reference["version"] or metadata["split"] != split:
        raise ValueError("Ecommerce split or reference model version differs from its training report.")
    train_rows, test = groups["train"], groups["test"]
    preprocessing = reference["preprocessing"]
    y = train_rows[label]
    model = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=.1, tree_method="hist",
                          scale_pos_weight=(y == 0).sum() / y.sum(), random_state=metadata["seed"], n_jobs=2)
    model.fit(preprocessing.transform(features(train_rows, "ecommerce")), y)
    matrix = preprocessing.transform(features(test, "ecommerce"))
    metrics = {}
    for name, estimator in (("Random Forest", reference["random_forest"]), ("XGBoost", model)):
        scores = estimator.predict_proba(matrix)[:, 1]
        ranked = pd.DataFrame({"day": test.purchase_time.dt.normalize(), "label": test[label],
                               "score": scores}).sort_values("score", ascending=False, kind="stable")
        daily = {}
        for budget in (10, 20, 50, 100):
            selected = ranked.groupby("day", sort=False).head(budget)
            daily[budget] = {"caught": int(selected.label.sum()), "reviewed": len(selected)}
        metrics[name] = {"ap": float(average_precision_score(test[label], scores)), "daily": daily}
    result = {"model": model, "preprocessing": preprocessing, "metrics": metrics, "split": split,
              "test_size": len(test), "frauds": int(test[label].sum()), "reference": reference["version"]}
    with NamedTemporaryFile(dir=directory, suffix=".joblib", delete=False) as temp:
        path = Path(temp.name)
    try:
        joblib.dump(result, path, compress=3)
        path.replace(directory / "ecommerce_xgboost.joblib")
    finally:
        path.unlink(missing_ok=True)
    print(json.dumps(metrics))


if __name__ == "__main__":
    train()
