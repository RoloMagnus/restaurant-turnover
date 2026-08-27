"""Experiment result tracking and promotion logic."""
from __future__ import annotations

from datetime import datetime, timezone
import json

import pandas as pd

from src import config


RESULT_COLUMNS = [
    "timestamp_utc",
    "experiment_id",
    "phase",
    "mode",
    "model_name",
    "target_transform",
    "featureset_version",
    "n_features",
    "cv_protocol",
    "seeds",
    "oof_rmse",
    "mae",
    "medae",
    "r2",
    "residual_bias",
    "fold_rmse_mean",
    "fold_rmse_std",
    "top10_rmse",
    "bottom90_rmse",
    "notes",
]


def _ensure_results_file() -> None:
    config.EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    if not config.EXPERIMENT_RESULTS_PATH.exists():
        pd.DataFrame(columns=RESULT_COLUMNS).to_csv(config.EXPERIMENT_RESULTS_PATH, index=False)


def append_result(row: dict) -> None:
    _ensure_results_file()
    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **row,
    }
    for col in RESULT_COLUMNS:
        payload.setdefault(col, None)
    pd.DataFrame([payload], columns=RESULT_COLUMNS).to_csv(
        config.EXPERIMENT_RESULTS_PATH,
        mode="a",
        header=False,
        index=False,
    )


def get_best_rmse() -> float | None:
    _ensure_results_file()
    df = pd.read_csv(config.EXPERIMENT_RESULTS_PATH)
    if df.empty:
        return None
    return float(df["oof_rmse"].min())


def should_promote(new_rmse: float, current_best_rmse: float | None) -> bool:
    if current_best_rmse is None:
        return True
    return float(new_rmse - current_best_rmse) <= config.PROMOTION_STRONG_DELTA_RMSE


def stringify_seeds(seeds: list[int] | tuple[int, ...]) -> str:
    return json.dumps(list(seeds))
