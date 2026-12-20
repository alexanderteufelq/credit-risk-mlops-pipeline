"""Unit tests for data preparation and stratified splitting."""

from pathlib import Path

import pandas as pd
import pytest

from src.config import TARGET_COL
from src.prepare import load_and_deduplicate, split_train_test


def test_split_train_test_preserves_stratification() -> None:
    df = pd.DataFrame(
        {
            "ID": range(100),
            "LIMIT_BAL": [50000.0] * 100,
            TARGET_COL: [0] * 80 + [1] * 20,
        }
    )
    train_df, test_df = split_train_test(df, test_size=0.2, random_state=42)

    assert len(train_df) == 80
    assert len(test_df) == 20
    assert train_df[TARGET_COL].mean() == pytest.approx(0.20)
    assert test_df[TARGET_COL].mean() == pytest.approx(0.20)


def test_load_and_deduplicate_raises_when_file_missing(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_and_deduplicate(tmp_path / "nonexistent.csv")
