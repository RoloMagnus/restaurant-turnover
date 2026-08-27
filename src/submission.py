"""Submission helpers with validation gates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


REQUIRED_COLUMNS = [config.ID_COL, config.TARGET_COL]


def validate_submission(df: pd.DataFrame, expected_rows: int | None = None) -> list[str]:
    issues: list[str] = []

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        issues.append(f"Missing required columns: {missing}")
        return issues

    if expected_rows is not None and len(df) != expected_rows:
        issues.append(f"Row count mismatch: expected={expected_rows}, got={len(df)}")

    if df[config.ID_COL].isna().any():
        issues.append("Found null IDs")

    if df[config.ID_COL].duplicated().any():
        issues.append("Found duplicate IDs")

    if df[config.TARGET_COL].isna().any():
        issues.append("Found null predictions")

    target_vals = df[config.TARGET_COL].to_numpy(dtype=float)
    if not np.isfinite(target_vals).all():
        issues.append("Found non-finite predictions")

    if (target_vals <= 0).any():
        issues.append("Found non-positive predictions")

    return issues


def write_submission(df: pd.DataFrame, path, expected_rows: int | None = None) -> None:
    issues = validate_submission(df, expected_rows=expected_rows)
    if issues:
        raise ValueError("Submission QA failed: " + " | ".join(issues))
    df[REQUIRED_COLUMNS].to_csv(path, index=False)


def build_submission(test_df: pd.DataFrame, prediction: np.ndarray) -> pd.DataFrame:
    return pd.DataFrame(
        {
            config.ID_COL: test_df[config.ID_COL].values,
            config.TARGET_COL: prediction,
        }
    )
