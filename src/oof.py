"""OOF prediction storage utilities."""
from __future__ import annotations

import pandas as pd

from src import config


def build_oof_frame(
    registration_numbers,
    fold_ids,
    actual,
    prediction,
    model_name: str,
    experiment_id: str,
) -> pd.DataFrame:
    df = pd.DataFrame(
        {
            config.ID_COL: registration_numbers,
            "fold": fold_ids,
            "actual": actual,
            "prediction": prediction,
            "model_name": model_name,
            "experiment_id": experiment_id,
        }
    )
    df["residual"] = df["actual"] - df["prediction"]
    return df


def save_oof_frame(df: pd.DataFrame, filename: str) -> None:
    path = config.OOF_DIR / filename
    df.to_csv(path, index=False)
