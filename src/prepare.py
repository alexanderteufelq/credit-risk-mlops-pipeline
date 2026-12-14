"""Data preparation stage: deduplicate raw records and persist stratified train/test splits."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    DATA_FILE,
    PROCESSED_DIR,
    RANDOM_STATE,
    TARGET_COL,
    TEST_DATA_FILE,
    TRAIN_DATA_FILE,
)
from src.features import deduplicate_records


def load_and_deduplicate(data_path: Path = DATA_FILE) -> pd.DataFrame:
    """Load raw UCI dataset and drop functional duplicates before splitting."""
    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found at {data_path}")
    raw = pd.read_csv(data_path)
    return deduplicate_records(raw)


def split_train_test(
    df: pd.DataFrame,
    test_size: float = 0.2,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/test split preserving the positive default ratio."""
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        stratify=df[TARGET_COL],
        random_state=random_state,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def prepare() -> None:
    """Run data preparation and write train/test parquet artifacts."""
    df = load_and_deduplicate()
    train_df, test_df = split_train_test(df, test_size=0.2, random_state=RANDOM_STATE)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    train_df.to_parquet(TRAIN_DATA_FILE, index=False)
    test_df.to_parquet(TEST_DATA_FILE, index=False)

    print(
        f"Saved prepared splits -> Train: {len(train_df):,} rows "
        f"(default={train_df[TARGET_COL].mean() * 100:.2f}%) | "
        f"Test: {len(test_df):,} rows "
        f"(default={test_df[TARGET_COL].mean() * 100:.2f}%)"
    )


if __name__ == "__main__":
    prepare()
