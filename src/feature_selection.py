"""Stage 3: keep the configured features and scale them.

The scaler is fitted on the training set only and reused on the test set, so
no information from the test period reaches the model.
"""
from pathlib import Path

import joblib
import pandas as pd
from sklearn.preprocessing import StandardScaler

from utils.data.preprocessing import save_csv
from utils.dvc.params import load_params


def build_features(
    train: pd.DataFrame, test: pd.DataFrame, features: list[str], target: str
) -> tuple[pd.DataFrame, pd.DataFrame, StandardScaler]:
    """Return scaled train/test frames (date, features, target) and the scaler."""
    scaler = StandardScaler().fit(train[features])

    def _transform(df: pd.DataFrame) -> pd.DataFrame:
        out = df[["date"]].copy()
        out[features] = scaler.transform(df[features])
        out[target] = df[target].to_numpy()
        return out

    return _transform(train), _transform(test), scaler


def main() -> None:
    params = load_params()
    paths = params["paths"]

    train = pd.read_csv(paths["train"])
    test = pd.read_csv(paths["test"])
    train_out, test_out, scaler = build_features(
        train, test, params["features"], params["target"]
    )

    save_csv(train_out, paths["train_features"])
    save_csv(test_out, paths["test_features"])
    Path(paths["scaler"]).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, paths["scaler"])
    print(f"{len(params['features'])} features scaled")


if __name__ == "__main__":
    main()
