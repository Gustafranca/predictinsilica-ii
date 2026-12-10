"""Stage 4: train the regression model configured in params.yaml."""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

from utils.dvc.params import load_params


def make_model(model_cfg: dict):
    """Build an unfitted estimator from the ``model`` section of params."""
    kind = model_cfg.get("type", "linear_regression")
    if kind == "linear_regression":
        return LinearRegression()
    if kind == "random_forest":
        return RandomForestRegressor(**model_cfg.get("random_forest", {}))
    raise ValueError(f"Unknown model type: {kind}")


def main() -> None:
    params = load_params()
    paths = params["paths"]

    train = pd.read_csv(paths["train_features"])
    model = make_model(params["model"])
    model.fit(train[params["features"]], train[params["target"]])

    Path(paths["model"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, paths["model"])
    print(f"Trained {type(model).__name__} -> {paths['model']}")


if __name__ == "__main__":
    main()
