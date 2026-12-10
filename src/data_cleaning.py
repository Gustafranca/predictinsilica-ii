"""Stage 1: read the raw CSV, fix types, average per hour and drop outliers."""
from utils.data.preprocessing import (
    coerce_numeric,
    read_raw,
    remove_outliers,
    resample,
    save_csv,
)
from utils.dvc.params import load_params


def main() -> None:
    params = load_params()
    cfg = params["data_cleaning"]

    df = read_raw(params["paths"]["raw"])
    df = coerce_numeric(df)
    df = resample(df, cfg.get("resample"))
    if cfg.get("remove_outliers", True):
        df = remove_outliers(df, params["features"], cfg.get("iqr_factor", 1.5))

    save_csv(df, params["paths"]["clean"])
    print(f"Cleaned data: {len(df)} rows -> {params['paths']['clean']}")


if __name__ == "__main__":
    main()
