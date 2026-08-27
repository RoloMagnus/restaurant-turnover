"""E03A/E03B: WR01/WR02 ensemble challenger studies."""
from __future__ import annotations

from pathlib import Path
import itertools
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config, data, metrics, models, validation
from src.pipeline import FeaturePipeline
from src.wr01_confirmation import _ridge_frame, _ridge_pipeline
from main import _prepare_model_matrices

OUTPUT_DIR = config.ARTIFACTS_DIR / "winner_replication"
SEEDS = tuple(config.REPEATED_CV_SEEDS)


def _load_base():
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    y = transformed[config.INTERNAL_TARGET].astype(float)
    X = transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
    return raw, transformed, X, y


def _frozen_oof(transformed):
    oof = pd.read_csv(config.OOF_DIR / "oof_all_models_20260826_021644.csv")
    ids = transformed[config.INTERNAL_ID_COL].to_numpy()
    wide = oof.pivot(index="Registration Number", columns="model_name", values="prediction").loc[ids]
    return wide


def _optimize(predictions, actual):
    names = list(predictions)
    matrix = np.column_stack([predictions[name] for name in names])
    objective = lambda weights: metrics.rmse(actual, matrix @ weights) / 1_000_000
    result = __import__("scipy").optimize.minimize(
        objective,
        np.full(len(names), 1 / len(names)),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1},
        options={"maxiter": 1000, "ftol": 1e-8},
    )
    weights = np.clip(result.x, 0, 1)
    weights /= weights.sum()
    return metrics.rmse(actual, matrix @ weights), dict(zip(names, weights))


def _four_model_study(transformed, X, y):
    wide = _frozen_oof(transformed)
    actual = y.to_numpy(float)
    base = {
        "catboost_v1": wide["catboost"].to_numpy(float),
        "ridge_v1": wide["ridge"].to_numpy(float),
        "elasticnet_v1": wide["elasticnet"].to_numpy(float),
    }
    wr01_files = {seed: pd.read_csv(OUTPUT_DIR / f"wr01_oof_predictions_{seed}.csv") for seed in SEEDS}
    rows = []
    for seed in SEEDS:
        wr01 = wr01_files[seed]["wr01_ridge_prediction"].to_numpy(float)
        predictions = {**base, "ridge_wr01": wr01}
        score, weights = _optimize(predictions, actual)
        frozen_blend = 0.50 * base["catboost_v1"] + 0.45 * base["ridge_v1"] + 0.05 * base["elasticnet_v1"]
        rows.append({
            "seed": seed,
            "frozen_blend_rmse": metrics.rmse(actual, frozen_blend),
            "optimized_four_model_rmse": score,
            "delta_vs_frozen_blend": score - metrics.rmse(actual, frozen_blend),
            **weights,
        })
    report = pd.DataFrame(rows)
    report.to_csv(OUTPUT_DIR / "e03a_wr01_four_model_blend_by_seed.csv", index=False)
    decision = {
        "mean_delta_vs_frozen_blend": float(report["delta_vs_frozen_blend"].mean()),
        "median_delta_vs_frozen_blend": float(report["delta_vs_frozen_blend"].median()),
        "std_delta_vs_frozen_blend": float(report["delta_vs_frozen_blend"].std(ddof=0)),
        "all_seeds_improved": bool((report["delta_vs_frozen_blend"] < 0).all()),
        "promotion_threshold": -100_000.0,
        "promote": bool(report["delta_vs_frozen_blend"].mean() <= -100_000 and (report["delta_vs_frozen_blend"] < 0).all()),
        "oof_only": True,
    }
    (OUTPUT_DIR / "e03a_wr01_ensemble_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return report


def _run_wr02_seed(transformed, X, y, seed):
    splits, _ = validation.get_target_stratified_splits(X, y, random_state=seed)
    numeric_X, _ = _prepare_model_matrices(X, X.copy())
    raw_pred = np.zeros(len(y), dtype=float)
    wr02_pred = np.zeros(len(y), dtype=float)
    for train_idx, valid_idx in splits:
        fit_mask = y.iloc[train_idx].to_numpy() < 100_000_000
        fit_idx = train_idx[fit_mask]
        raw = models.get_ridge(alpha=10.0)
        raw.fit(numeric_X.iloc[train_idx], y.iloc[train_idx])
        raw_pred[valid_idx] = raw.predict(numeric_X.iloc[valid_idx])
        wr02 = _ridge_pipeline(_ridge_frame(X.iloc[fit_idx]))
        wr02.fit(_ridge_frame(X.iloc[fit_idx]), y.iloc[fit_idx].to_numpy())
        wr02_pred[valid_idx] = wr02.predict(_ridge_frame(X.iloc[valid_idx]))
    return raw_pred, wr02_pred


def _wr02_study(transformed, X, y):
    wide = _frozen_oof(transformed)
    actual = y.to_numpy(float)
    frozen_blend = 0.50 * wide["catboost"].to_numpy(float) + 0.45 * wide["ridge"].to_numpy(float) + 0.05 * wide["elasticnet"].to_numpy(float)
    rows = []
    for seed in SEEDS:
        raw_ridge, wr02 = _run_wr02_seed(transformed, X, y, seed)
        rows.append({
            "seed": seed,
            "frozen_ridge_rmse": metrics.rmse(actual, raw_ridge),
            "wr02_ridge_rmse": metrics.rmse(actual, wr02),
            "delta_vs_ridge": metrics.rmse(actual, wr02) - metrics.rmse(actual, raw_ridge),
            "frozen_blend_rmse": metrics.rmse(actual, frozen_blend),
            "delta_vs_blend": metrics.rmse(actual, wr02) - metrics.rmse(actual, frozen_blend),
            "wr02_mae": metrics.mae(actual, wr02),
            "wr02_medae": metrics.medae(actual, wr02),
            "wr02_bias": metrics.residual_bias(actual, wr02),
            "wr02_prediction_std": float(np.std(wr02)),
        })
    report = pd.DataFrame(rows)
    report.to_csv(OUTPUT_DIR / "e03b_wr02_confirmation.csv", index=False)
    decision = {
        "mean_delta_vs_frozen_blend": float(report["delta_vs_blend"].mean()),
        "median_delta_vs_frozen_blend": float(report["delta_vs_blend"].median()),
        "std_delta_vs_frozen_blend": float(report["delta_vs_blend"].std(ddof=0)),
        "all_seeds_improved_vs_frozen_blend": bool((report["delta_vs_blend"] < 0).all()),
        "promotion_threshold": -100_000.0,
        "promote": bool(report["delta_vs_blend"].mean() <= -100_000 and (report["delta_vs_blend"] < 0).all()),
        "oof_only": True,
    }
    (OUTPUT_DIR / "e03b_wr02_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return report


def run():
    _, transformed, X, y = _load_base()
    # WR01 OOF files are created by the preceding genuine confirmation.
    if not all((OUTPUT_DIR / f"wr01_oof_predictions_{seed}.csv").exists() for seed in SEEDS):
        raise FileNotFoundError("Run src.wr01_confirmation before E03A")
    return _four_model_study(transformed, X, y), _wr02_study(transformed, X, y)


if __name__ == "__main__":
    four, two = run()
    print("E03A")
    print(four.to_string(index=False))
    print("E03B")
    print(two.to_string(index=False))
