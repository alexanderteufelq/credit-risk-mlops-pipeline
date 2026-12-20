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
        "models/constrained_model.joblib",
        "models/constrained_metadata.json",
        "models/unconstrained_model.joblib",
        "models/unconstrained_metadata.json",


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


rule train_constrained:
    input:
        script="src/train.py",
        train="data/processed/train.parquet",
        test="data/processed/test.parquet",
        config="src/config.py",
        features="src/features.py",
        woe="src/woe.py",
        evaluate="src/evaluate.py",
    output:
        model="models/constrained_model.joblib",
        metadata="models/constrained_metadata.json",
    shell:
        "python -m src.train --track constrained"


rule train_unconstrained:
    input:
        script="src/train.py",
        train="data/processed/train.parquet",
        test="data/processed/test.parquet",
        config="src/config.py",
        features="src/features.py",
        evaluate="src/evaluate.py",
    output:
        model="models/unconstrained_model.joblib",
        metadata="models/unconstrained_metadata.json",
    shell:
        "python -m src.train --track unconstrained"
