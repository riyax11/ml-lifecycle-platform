# ML Lifecycle Platform

![CI](https://github.com/riyax11/ml-lifecycle-platform/actions/workflows/ci.yml/badge.svg)

An end-to-end, automated machine learning lifecycle: versioned data, tracked experiments, quality-gated model promotion, a containerised prediction API, CI/CD, and drift monitoring with alerts. The model (customer churn on the Telco dataset) is deliberately simple. The engineering around it is the project.

**Live demo:** https://ml-lifecycle-platform.onrender.com/docs (free tier, so the first request after idle can take about a minute)

## Architecture

```mermaid
flowchart LR
    A["Raw data<br/>(DVC)"] --> B["Data validation"]
    B --> C["Train 3 models<br/>(MLflow tracking)"]
    C --> D{"Promotion gate"}
    D -->|"passes quality bar<br/>and beats champion"| E["Model Registry<br/>(champion alias)"]
    D -->|"fails"| R["Rejected"]
    E --> F["FastAPI + Docker"]
    F --> G["Prediction log"]
    G --> H["Drift monitor<br/>(PSI + Evidently)"]
    H -->|"drift found"| I["Alert<br/>(Telegram / log)"]
    I --> J["Retrain"]
    J --> C
```

## What it does

| Stage | Tool | What happens |
|---|---|---|
| Data versioning | DVC | The dataset is tracked by a small pointer file, and the data itself lives in a DVC remote |
| Data validation | pandas | Schema, value ranges, labels and churn rate are checked before training |
| Training | scikit-learn, XGBoost | Logistic regression, random forest and XGBoost, each inside one preprocessing pipeline |
| Experiment tracking | MLflow | Parameters, metrics, the model and the data version are logged for every run |
| Promotion gate | MLflow Model Registry | A model becomes `champion` only if it clears minimum F1 and ROC-AUC and beats the current champion |
| Serving | FastAPI, Docker | Validated `/predict` endpoint and `/health`, with every prediction logged |
| CI/CD | GitHub Actions | On every push: pull data, validate, run 20 tests, build and smoke-test the Docker image |
| Deployment | Render | The Docker image is built and deployed from the repo after CI checks pass |
| Monitoring | PSI, Evidently | Live traffic is compared with the training data, with an Evidently HTML report |
| Alerts and retraining | Telegram, local log | An alert is sent on drift, and `--retrain` re-runs training and the promotion gate |

## Results

Metrics on a stratified 20% test set. Only about 27% of customers churn, so F1 and recall matter more than accuracy here.

| Model | F1 | ROC-AUC | Recall | Precision | Accuracy |
|---|---|---|---|---|---|
| Logistic regression | 0.614 | 0.841 | 0.783 | 0.504 | 0.738 |
| Random forest | 0.611 | 0.838 | 0.695 | 0.545 | 0.765 |
| XGBoost | 0.626 | 0.840 | 0.775 | 0.525 | 0.754 |

The three models are close, which is typical for this dataset. Accuracy alone would favour the random forest, while F1 and recall favour the other two, which is why the promotion gate looks at several metrics.

![Model comparison](docs/model-comparison.png)

## Screenshots

**Prediction API**

![API docs](docs/api-docs.png)

**Drift report on simulated traffic** (7 of 19 columns drifted)

![Drift report](docs/drift-report.png)

**CI pipeline**

![CI pipeline](docs/ci-green.png)

## Quick start

```bash
git clone https://github.com/riyax11/ml-lifecycle-platform.git
cd ml-lifecycle-platform
python -m venv .venv
.venv\Scripts\activate          # Mac/Linux: source .venv/bin/activate
pip install -r requirements-ci.txt evidently
dvc pull                         # fetches the dataset

python src/validate.py           # data checks
python src/train.py              # trains 3 models, logs to MLflow
python -m src.register           # promotion gate
python -m src.export_model       # exports the champion to model/
uvicorn app.main:app --reload    # http://127.0.0.1:8000/docs
pytest                           # 20 tests
```

Run the API in Docker:

```bash
docker build -t churn-api .
docker run -p 8000:8000 churn-api
```

Python 3.10 is recommended.

## Drift monitoring demo

```bash
python -m src.simulate_traffic --n 300 --reset           # normal traffic
python -m src.monitor                                    # no drift
python -m src.simulate_traffic --n 300 --drift --reset   # new, short-tenure customers
python -m src.monitor                                    # drift detected, alert saved
python -m src.monitor --retrain                          # retrain, then the promotion gate decides
```

Alerts are always saved to `logs/alerts.log`. To also get them on Telegram, put `TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID` in a `.env` file.

## Project structure

```
app/                  FastAPI service
src/
  train.py            training and MLflow tracking
  validate.py         data quality checks
  register.py         promotion gate and model registry
  export_model.py     exports the champion for serving
  monitor.py          drift detection, Evidently report, retrain trigger
  alerts.py           Telegram and local alerts
  simulate_traffic.py normal and drifted traffic for demos
  plot_results.py     draws the model comparison chart from MLflow
tests/                20 automated tests
model/                exported champion model
dvc-store/            DVC remote, kept in the repo so CI needs no credentials
.github/workflows/    CI pipeline
params.yaml           all settings in one place
```

## Design decisions

- **Promotion gate:** a new model never goes live just because it was trained last. It has to clear a quality bar and beat the current champion.
- **Drift uses PSI computed in the project's own tested code.** Evidently produces the visual report, but the alert logic does not depend on its output format, which has changed between versions. Both methods flagged the same 7 columns in the demo.
- **No ground-truth labels in production.** True churn labels arrive months later, so performance is watched through prediction drift: in the demo, the mean predicted churn probability jumped from 0.39 to 0.73.
- **DVC storage lives inside the repo.** The dataset is about 1 MB, so this lets CI pull data with no credentials. For larger data, switching to S3 or GCS is a one-line change of the DVC remote URL.
- **Free-tier hosting:** the live API sleeps when idle, and its filesystem resets on restart, so monitoring runs outside the deployed service.

## Limitations and next steps

- Schedule the monitor (for example a nightly GitHub Action) against a persistent prediction store.
- Add true labels when they become available and track real model performance.
- Move DVC storage to cloud object storage and add API authentication.