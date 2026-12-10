"""Stage 2: time-based train/test split."""
import pandas as pd

from utils.data.preprocessing import save_csv, split_by_period
from utils.dvc.params import load_params


def main() -> None:
    params = load_params()
    paths = params["paths"]

    df = pd.read_csv(paths["clean"], parse_dates=["date"])
    train, test = split_by_period(df, **params["data_split"])

    save_csv(train, paths["train"])
    save_csv(test, paths["test"])
    print(f"Train: {len(train)} rows | Test: {len(test)} rows")


if __name__ == "__main__":
    main()
