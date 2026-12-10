"""Data preparation helpers shared by the pipeline stages."""
from pathlib import Path

import pandas as pd


def read_raw(path: str | Path) -> pd.DataFrame:
    """Read the Kaggle CSV, which uses a comma as the decimal separator."""
    return pd.read_csv(path, decimal=",", parse_dates=["date"])


def coerce_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Convert every column except ``date`` to numbers and drop broken rows."""
    out = df.copy()
    for col in out.columns.drop("date", errors="ignore"):
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(
                out[col].astype(str).str.replace(",", ".", regex=False),
                errors="coerce",
            )
    return out.dropna().drop_duplicates().reset_index(drop=True)


def resample(df: pd.DataFrame, rule: str | None) -> pd.DataFrame:
    """Average all columns over ``rule`` windows (e.g. "1h"); None keeps rows as-is."""
    if not rule:
        return df
    return (
        df.set_index("date").resample(rule).mean().dropna().reset_index()
    )


def remove_outliers(
    df: pd.DataFrame, columns: list[str], factor: float = 1.5
) -> pd.DataFrame:
    """Drop rows outside ``factor`` x IQR on any of ``columns``.

    Bounds are computed once on the input, so the order of the columns does
    not change the result.
    """
    mask = pd.Series(True, index=df.index)
    for col in columns:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        mask &= df[col].between(q1 - factor * iqr, q3 + factor * iqr)
    return df.loc[mask].reset_index(drop=True)


def split_by_period(
    df: pd.DataFrame,
    train_start: str,
    train_end: str,
    test_start: str,
    test_end: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split on the ``date`` column into train and test periods."""
    dates = pd.to_datetime(df["date"])
    train = df[dates.between(pd.Timestamp(train_start), pd.Timestamp(train_end))]
    test = df[dates.between(pd.Timestamp(test_start), pd.Timestamp(test_end))]
    if train.empty or test.empty:
        raise ValueError(
            "Empty train or test set: check the data_split dates in params.yaml"
        )
    return train.reset_index(drop=True), test.reset_index(drop=True)


def save_csv(df: pd.DataFrame, path: str | Path) -> None:
    """Write ``df`` to ``path``, creating parent folders."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
