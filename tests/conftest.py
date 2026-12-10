"""Builds a small synthetic dataset with the same layout as the Kaggle CSV."""
import numpy as np
import pandas as pd
import pytest
import yaml

ROOT_PARAMS = "params.yaml"


@pytest.fixture
def params():
    with open(ROOT_PARAMS, encoding="utf-8") as file:
        return yaml.safe_load(file)


def make_raw(params, hours=24 * 200, rows_per_hour=3, seed=0) -> pd.DataFrame:
    """Raw-like frame: several sensor rows per hour, one lab value per hour."""
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2017-03-10", periods=hours, freq="h")
    stamps = dates.repeat(rows_per_hour) + pd.to_timedelta(
        np.tile(np.arange(rows_per_hour) * 20, hours), unit="s"
    )
    n = len(stamps)
    df = pd.DataFrame({"date": stamps})
    for col in params["features"]:
        df[col] = rng.normal(100, 10, n)
    signal = 0.05 * (df["Amina Flow"] - 100) - 0.03 * (df["Ore Pulp pH"] - 100)
    hourly_noise = np.repeat(rng.normal(0, 0.2, hours), rows_per_hour)
    df[params["target"]] = 2.3 + signal + hourly_noise
    df["% Iron Concentrate"] = 65 - df[params["target"]]
    return df


def write_raw_csv(df: pd.DataFrame, path) -> None:
    """Write like Kaggle: comma decimal separator, everything quoted."""
    out = df.copy()
    out["date"] = out["date"].dt.strftime("%Y-%m-%d %H:%M:%S")
    for col in out.columns.drop("date"):
        out[col] = out[col].map(lambda v: f"{v:.4f}".replace(".", ","))
    out.to_csv(path, index=False)
