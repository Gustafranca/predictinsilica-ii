import pandas as pd
import pytest

from conftest import make_raw, write_raw_csv
from utils.data.preprocessing import (
    coerce_numeric,
    read_raw,
    remove_outliers,
    resample,
    split_by_period,
)


def test_read_raw_parses_comma_decimals(tmp_path, params):
    path = tmp_path / "raw.csv"
    write_raw_csv(make_raw(params, hours=5), path)
    df = coerce_numeric(read_raw(path))
    assert pd.api.types.is_datetime64_any_dtype(df["date"])
    assert pd.api.types.is_float_dtype(df[params["target"]])
    assert len(df) == 15


def test_resample_gives_one_row_per_hour(params):
    df = resample(make_raw(params, hours=10, rows_per_hour=4), "1h")
    assert len(df) == 10
    assert df["date"].is_unique


def test_remove_outliers_drops_extreme_rows():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 2.0, 1000.0], "b": [1.0] * 5})
    out = remove_outliers(df, ["a", "b"])
    assert out["a"].max() < 1000


def test_split_by_period_is_disjoint(params):
    df = resample(make_raw(params), "1h")
    train, test = split_by_period(df, **params["data_split"])
    assert train["date"].max() < test["date"].min()


def test_split_raises_on_empty_period(params):
    df = resample(make_raw(params, hours=24), "1h")
    with pytest.raises(ValueError):
        split_by_period(df, **params["data_split"])
