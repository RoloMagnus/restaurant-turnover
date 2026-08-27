"""Evaluation metrics."""
import numpy as np
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)


def mae(y_true, y_pred) -> float:
    return float(mean_absolute_error(np.asarray(y_true), np.asarray(y_pred)))


def medae(y_true, y_pred) -> float:
    return float(median_absolute_error(np.asarray(y_true), np.asarray(y_pred)))


def r2(y_true, y_pred) -> float:
    return float(r2_score(np.asarray(y_true), np.asarray(y_pred)))


def residual_bias(y_true, y_pred) -> float:
    residuals = np.asarray(y_true) - np.asarray(y_pred)
    return float(np.mean(residuals))


def segmented_rmse(
    y_true,
    y_pred,
    top_frac: float = 0.10,
) -> dict[str, float]:
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    threshold = np.quantile(y_true_arr, 1.0 - top_frac)
    top_mask = y_true_arr >= threshold
    bottom_mask = ~top_mask
    return {
        "top_rmse": rmse(y_true_arr[top_mask], y_pred_arr[top_mask]),
        "bottom_rmse": rmse(y_true_arr[bottom_mask], y_pred_arr[bottom_mask]),
        "threshold": float(threshold),
    }


def diagnostic_metrics(y_true, y_pred, fold_rmse_scores: list[float] | None = None) -> dict[str, float]:
    segment = segmented_rmse(y_true, y_pred, top_frac=0.10)
    metrics = {
        "oof_rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "medae": medae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "residual_bias": residual_bias(y_true, y_pred),
        "top10_rmse": segment["top_rmse"],
        "bottom90_rmse": segment["bottom_rmse"],
    }
    if fold_rmse_scores is not None and len(fold_rmse_scores) > 0:
        metrics["fold_rmse_mean"] = float(np.mean(fold_rmse_scores))
        metrics["fold_rmse_std"] = float(np.std(fold_rmse_scores))
    return metrics
