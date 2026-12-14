from pathlib import Path
from snakemake.exceptions import WorkflowError

RAW_DATA = "data/UCI_Credit_Card.csv"
UCI_DOWNLOAD_URL = "https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients"

if not Path(RAW_DATA).exists():
    raise WorkflowError(
        f"Raw dataset not found at '{RAW_DATA}'. "
        f"Download 'Default of Credit Card Clients' from {UCI_DOWNLOAD_URL} "
        f"and place the CSV at '{RAW_DATA}'."
    )


rule all:
    input:
        "models/credit_risk_model.joblib",
        "models/model_metadata.json",


rule prepare:
    input:
        script="src/prepare.py",
        data=RAW_DATA,
        config="src/config.py",
        features="src/features.py",
    output:
        train="data/processed/train.parquet",
        test="data/processed/test.parquet",
    shell:
        "python -m src.prepare"


rule train:
    input:
        script="src/train.py",
        train="data/processed/train.parquet",
        test="data/processed/test.parquet",
        config="src/config.py",
        features="src/features.py",
        evaluate="src/evaluate.py",
    output:
        model="models/credit_risk_model.joblib",
        metadata="models/model_metadata.json",
    shell:
        "python -m src.train"
