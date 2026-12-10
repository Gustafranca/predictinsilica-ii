"""Stage 6: write the test-period predictions next to the real values."""
import joblib
import pandas as pd

from utils.data.preprocessing import save_csv
from utils.dvc.params import load_params


def main() -> None:
    params = load_params()
    paths = params["paths"]
    target = params["target"]

    test = pd.read_csv(paths["test_features"])
    model = joblib.load(paths["model"])

    out = pd.DataFrame(
        {
            "date": test["date"],
            "actual": test[target],
            "predicted": model.predict(test[params["features"]]),
        }
    )
    out["error"] = out["predicted"] - out["actual"]
    save_csv(out, paths["predictions"])
    print(f"{len(out)} predictions -> {paths['predictions']}")


if __name__ == "__main__":
    main()
