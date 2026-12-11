# Credit Risk Scoring — End-to-End MLOps Pipeline

Production-oriented credit default prediction pipeline built with **LightGBM**, **MLflow**, **FastAPI**, **Docker**, and automated **data drift monitoring**.

## Business Problem

In credit risk and collections, standard classification accuracy or a default `0.50` probability threshold ignores asymmetric business costs:
- **False Negative (approving a defaulter):** high principal loss.
- **False Positive (rejecting a good borrower):** lost interest/margin opportunity.

This project frames model evaluation around **expected business cost** and packages the full lifecycle—from reproducible feature engineering and experiment tracking to containerized REST serving and drift detection.

## Architecture

```text
raw data ─▶ features.py ─▶ train.py (Stratified CV + MLflow) ─▶ models/model.joblib
                                                                        │
                 monitor.py (PSI / KS Drift Check) ◀────────────────────┼──▶ api.py (FastAPI + Docker)
```

## Project Structure

```text
├── .github/workflows/ci.yml    # Automated linting (ruff) & tests (pytest)
├── data/                       # Dataset folder (gitignored)
├── models/                     # Saved model & metadata artifacts
├── notebooks/                  # Exploratory analysis & business framing
├── src/
│   ├── config.py               # Paths, features, and business cost assumptions
│   ├── features.py             # Reproducible feature engineering
│   ├── evaluate.py             # ROC-AUC, PR-AUC & cost-optimal threshold tuning
│   ├── train.py                # Baseline vs LightGBM training + MLflow logging
│   ├── monitor.py              # Population Stability Index (PSI) & KS drift checks
│   └── api.py                  # FastAPI service (/health, /predict)
├── tests/                      # Unit & API integration tests
├── Dockerfile
├── Makefile
└── pyproject.toml
```

## Quickstart

### 1. Install dependencies
```bash
make install
```

### 2. Train models & log to MLflow
*(Runs on a synthetic credit dataset by default if no CSV is provided in `data/`, so you can test the pipeline immediately.)*
```bash
make train
mlflow ui --port 5000
```

### 3. Run tests & linter
```bash
make test
make lint
```

### 4. Serve the API locally or with Docker
```bash
make api
# or
make docker-build && make docker-run
```

Example request:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "credit_limit": 50000,
    "age": 34,
    "utilization_ratio": 0.42,
    "months_past_due": 0,
    "payment_to_bill_ratio": 0.85,
    "num_late_payments_6m": 0
  }'
```

## Results
*TODO: Update with your final dataset metrics after running `make train`.*

| Model | ROC-AUC | PR-AUC | Optimal Threshold | Expected Cost / 1k Loans |
|---|---|---|---|---|
| Logistic Regression (Baseline) | — | — | — | — |
| LightGBM | — | — | — | — |
