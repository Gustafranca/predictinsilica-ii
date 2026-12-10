"""Runs every stage in order on synthetic data, the way `dvc repro` does."""
import json
import shutil
from pathlib import Path

import pandas as pd

import data_cleaning
import data_split
import feature_selection
import model_evaluation
import model_training
import prediction
from conftest import make_raw, write_raw_csv

ROOT = Path(__file__).resolve().parents[1]


def test_full_pipeline(tmp_path, monkeypatch, params):
    shutil.copy(ROOT / "params.yaml", tmp_path / "params.yaml")
    raw = tmp_path / params["paths"]["raw"]
    raw.parent.mkdir(parents=True)
    write_raw_csv(make_raw(params), raw)
    monkeypatch.chdir(tmp_path)

    for stage in (
        data_cleaning,
        data_split,
        feature_selection,
        model_training,
        model_evaluation,
        prediction,
    ):
        stage.main()

    metrics = json.loads(Path(params["paths"]["metrics"]).read_text())
    assert metrics["model"]["rmse"] < metrics["baseline_mean"]["rmse"]
    assert metrics["model"]["r2"] > 0.5

    preds = pd.read_csv(params["paths"]["predictions"])
    assert list(preds.columns) == ["date", "actual", "predicted", "error"]
    assert len(preds) == metrics["n_test"]
