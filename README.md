# Credit Risk Scoring — End-to-End MLOps Pipeline

Production-oriented credit default prediction pipeline built with **LightGBM**, **MLflow**, **FastAPI**, **Docker**, and automated **data drift monitoring**.

## Business Problem

In credit risk and collections, standard classification accuracy or a default `0.50` probability threshold ignores asymmetric business costs:
- **False Negative (approving a defaulter):** high principal loss.
- **False Positive (rejecting a good borrower):** lost interest/margin opportunity.

This project frames model evaluation around **expected business cost** and packages the full lifecycle—from reproducible feature engineering and experiment tracking to containerized REST serving and drift detection.

### Modeling Strategy & Regulatory Constraints

To reflect real-world credit underwriting requirements (including the obligation to explain adverse/rejection decisions to applicants), the project evaluates **two modeling tracks**:
- **Unconstrained Model (Benchmark):** Maximizes predictive performance without feature or interpretability restrictions (e.g., LightGBM / XGBoost).
- **Constrained Model (Explainable & Compliant):** Uses an intrinsically interpretable model (e.g., Logistic Regression / Scorecard with WoE, or EBM) so individual rejections can be backed by clear, auditable reason codes.
- **Protected & Sensitive Features:** Discriminatory attributes such as `SEX` are excluded from the constrained model (and `MARRIAGE` is evaluated for CV lift and compliance). `AGE` is excluded from the constrained model to avoid age-based rejection reason codes (credit capacity/over-indebtedness should be reflected by financial behavior and credit policy), while remaining in the unconstrained benchmark and post-hoc fairness/drift monitoring.

## Dataset

This project uses the **Default of Credit Card Clients** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients), covering credit card clients in Taiwan from April 2005 to September 2005 (30,000 clients, 25 variables including demographics, credit limits, repayment status, monthly bill statements, previous payments, and the target `default.payment.next.month`).

- Place the raw CSV at `data/UCI_Credit_Card.csv` (raw data files are gitignored).
- See [data/README.md](data/README.md) for the full 25-variable data dictionary and source citation.

## Architecture

```text
raw data ─▶ features.py ─▶ train.py (Stratified CV + MLflow) ─▶ models/model.joblib
                                                                        │
                 monitor.py (PSI / KS Drift Check) ◀────────────────────┼──▶ api.py (FastAPI + Docker)
```

## Project Structure

```text
├── .github/workflows/ci.yml    # Automated linting (ruff) & tests (pytest)
├── data/                       # Dataset folder (raw CSVs gitignored) & data dictionary (README.md)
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
    "LIMIT_BAL": 50000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 34,
    "PAY_0": 0, "PAY_2": 0, "PAY_3": 0, "PAY_4": 0, "PAY_5": 0, "PAY_6": 0,
    "BILL_AMT1": 21000, "BILL_AMT2": 20000, "BILL_AMT3": 18000,
    "BILL_AMT4": 15000, "BILL_AMT5": 12000, "BILL_AMT6": 10000,
    "PAY_AMT1": 17000, "PAY_AMT2": 2000, "PAY_AMT3": 2000,
    "PAY_AMT4": 2000, "PAY_AMT5": 2000, "PAY_AMT6": 2000
  }'
```

## Results
Evaluated on the held-out stratified test split (`5,993` deduplicated clients; `22.13%` default rate) using thresholds tuned via 5-fold CV on `train` (`23,972` clients) under `COST_FN = 5.0` vs. `COST_FP = 1.0`.

| Track | Model | ROC-AUC | PR-AUC | KS | Lift@5% | Lift@10% | Optimal Threshold | Expected Cost / 1k |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Constrained | Logistic Regression (Scaled) | 0.7625 | 0.5276 | 0.4155 | 3.27 | 3.08 | 0.39 | 578.34 |
| Constrained | Logistic Regression (WoE / IV) | **0.7640** | 0.5213 | 0.4111 | 3.25 | **3.15** | 0.40 | **574.67** |
| Constrained | Decision Tree (max_depth=6) | 0.7620 | **0.5278** | 0.4115 | **3.49** | **3.15** | 0.39 | 594.19 |
| Unconstrained | LightGBM | **0.7789** | **0.5640** | **0.4250** | **3.57** | **3.15** | 0.43 | 570.17 |
| Unconstrained | XGBoost | 0.7784 | 0.5571 | 0.4181 | 3.51 | **3.15** | 0.42 | **561.99** |

## Acknowledgements

Dataset source: Lichman, M. (2013). *UCI Machine Learning Repository* [http://archive.ics.uci.edu/ml]. Irvine, CA: University of California, School of Information and Computer Science.
