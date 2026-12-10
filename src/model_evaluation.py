"""Stage 5: score the model on the test period and write metrics for DVC."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from utils.dvc.params import load_params


def regression_metrics(y_true, y_pred) -> dict:
    """MAE, RMSE and R2 rounded for readable diffs in `dvc metrics show`."""
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main() -> None:
    params = load_params()
    paths = params["paths"]
    features, target = params["features"], params["target"]

    train = pd.read_csv(paths["train_features"])
    test = pd.read_csv(paths["test_features"])
    model = joblib.load(paths["model"])

    metrics = {
        "model": regression_metrics(test[target], model.predict(test[features])),
        # Always predicting the training mean: the model must beat this.
        "baseline_mean": regression_metrics(
            test[target], np.full(len(test), train[target].mean())
        ),
        "n_test": int(len(test)),
    }

    Path(paths["metrics"]).parent.mkdir(parents=True, exist_ok=True)
    Path(paths["metrics"]).write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
