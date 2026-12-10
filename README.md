# PredictInSilica-II: Silica Prediction in a Mining Flotation Plant

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange?logo=scikitlearn)
![DVC](https://img.shields.io/badge/DVC-pipeline-purple?logo=dvc)
![pytest](https://img.shields.io/badge/tests-pytest-green?logo=pytest)

<img src="docs/flotation-froth.jpeg" alt="Froth in a flotation column" width="420" align="right">

Predicts the **% of silica (impurity) in the iron ore concentrate** of a froth
flotation plant from process sensor data, so operators can act before the lab
result comes back.

The project started as the analysis that got me my internship and was then
refactored into a reproducible ML pipeline with DVC, tests and linting.

<br clear="right">

---

## The problem

Froth flotation separates iron ore from silica: air bubbles carry the silica
up and out while the iron concentrate stays below. The silica content of the
concentrate is only known after a lab test, roughly once per hour. Predicting
it from the plant's sensors (pulp flow, pH, density, reagent flows, column air
flow and levels) gives an earlier signal.

**Dataset:** [Quality Prediction in a Mining Process](https://www.kaggle.com/datasets/edumagalhaes/quality-prediction-in-a-mining-process)
(Kaggle), March to September 2017, about 737k rows sampled every 20 seconds.

---

## Pipeline

```mermaid
flowchart LR
    A[raw CSV<br/>Kaggle] --> B[data_cleaning<br/>types, hourly mean,<br/>IQR outliers]
    B --> C[data_split<br/>train: Mar-Jul<br/>test: Aug-Sep]
    C --> D[feature_selection<br/>21 process vars,<br/>scaler fit on train]
    D --> E[model_training<br/>linear / random forest]
    E --> F[model_evaluation<br/>MAE, RMSE, R² vs baseline]
    E --> G[prediction<br/>test predictions]
```

Each box is a DVC stage in [`dvc.yaml`](dvc.yaml), and every setting lives in
[`params.yaml`](params.yaml). Choices worth noting:

- **Hourly averages.** The target is a lab value repeated across ~180 sensor
  rows per hour, so the data is averaged per hour.
- **Time-based split.** The model trains on the past and is tested on the most
  recent weeks, as it would be used in the plant.
- **No leakage.** `% Iron Concentrate` is excluded (it is measured together
  with the target) and the scaler is fitted on the training set only.
- **Baseline.** Metrics are reported next to a "predict the training mean"
  baseline, so a good-looking R² cannot hide a useless model.

---

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
```

Download the dataset into `data/raw/` (requires a [Kaggle API token](https://www.kaggle.com/docs/api)):

```bash
kaggle datasets download -d edumagalhaes/quality-prediction-in-a-mining-process -p data/raw --unzip
```

Run the whole pipeline and see the metrics:

```bash
dvc repro
dvc metrics show
```

Try another model by changing `model.type` in `params.yaml` to `random_forest`
and running `dvc repro` again; `dvc metrics diff` compares the two runs.

### Tests and lint

```bash
pytest                 # runs every stage end to end on synthetic data
pre-commit run -a      # flake8 and basic file checks
```

---

## Project structure

```text
predictinsilica-ii/
├── data/                  # raw / processed / interim (not versioned)
├── docs/                  # images used in this README
├── notebooks/
│   └── exploration.ipynb  # original EDA (Portuguese)
├── src/
│   ├── data_cleaning.py
│   ├── data_split.py
│   ├── feature_selection.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   ├── prediction.py
│   └── utils/             # preprocessing helpers, params loader
├── tests/                 # pytest suite with a synthetic dataset
├── dvc.yaml               # pipeline stages
├── params.yaml            # features, paths, split dates, model
└── requirements*.txt
```

---

## Roadmap

- [x] Exploratory analysis
- [x] Reproducible DVC pipeline with params and metrics
- [x] Automated tests and linting
- [ ] DVC remote storage for the dataset and models
- [ ] Prediction API (Flask or FastAPI) in a Docker image
- [ ] Monitoring for data drift

---

## License

[MIT](LICENSE)
