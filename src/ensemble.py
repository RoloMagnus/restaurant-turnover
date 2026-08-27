"""Ensembling utilities on OOF predictions only."""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src import metrics


def average_predictions(predictions: list[np.ndarray], weights: list[float] | None = None) -> np.ndarray:
    preds = np.column_stack(predictions)
    if weights is None:
        return preds.mean(axis=1)
    w = np.asarray(weights, dtype=float)
    w = w / w.sum()
    return preds @ w


def residual_correlation_matrix(oof_frame: pd.DataFrame) -> pd.DataFrame:
    pivot = oof_frame.pivot_table(index="Registration Number", columns="model_name", values="residual")
    return pivot.corr()


def search_weighted_ensemble(
    y_true: np.ndarray,
    prediction_map: dict[str, np.ndarray],
    step: float = 0.05,
) -> dict:
    model_names = list(prediction_map.keys())
    if len(model_names) < 2:
        only_name = model_names[0]
        return {
            "weights": {only_name: 1.0},
            "rmse": metrics.rmse(y_true, prediction_map[only_name]),
            "prediction": prediction_map[only_name],
        }

    grid = np.arange(0.0, 1.0 + step, step)
    best = None
    best_pred = None

    for weights in itertools.product(grid, repeat=len(model_names)):
        if np.isclose(sum(weights), 0.0):
            continue
        if not np.isclose(sum(weights), 1.0, atol=1e-6):
            continue

        preds = [prediction_map[name] for name in model_names]
        ens = average_predictions(preds, list(weights))
        score = metrics.rmse(y_true, ens)
        if best is None or score < best:
            best = score
            best_pred = ens
            best_weights = dict(zip(model_names, [float(w) for w in weights]))

    return {
        "weights": best_weights,
        "rmse": float(best),
        "prediction": best_pred,
    }


def train_oof_stacker(
    base_oof_predictions: pd.DataFrame,
    y_true: np.ndarray,
    alpha: float = 1.0,
) -> dict:
    """Train a simple level-2 ridge stacker on OOF base model predictions."""
    model = Ridge(alpha=alpha)
    model.fit(base_oof_predictions, y_true)
    pred = model.predict(base_oof_predictions)
    return {
        "model": model,
        "oof_prediction": pred,
        "oof_rmse": metrics.rmse(y_true, pred),
        "coefs": dict(zip(base_oof_predictions.columns.tolist(), model.coef_.tolist())),
        "intercept": float(model.intercept_),
    }
