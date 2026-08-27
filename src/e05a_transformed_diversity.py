"""E05A: transformed-target linear diversity study against Champion V2."""
from __future__ import annotations

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from scipy.optimize import minimize

from src import config, data, metrics, validation
from src.pipeline import FeaturePipeline
from src.wr01_confirmation import _ridge_frame

OUTPUT_DIR = config.EXPERIMENTS_DIR
SEEDS = tuple(config.REPEATED_CV_SEEDS)
PROMOTION_THRESHOLD = -50_000.0


def _load():
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    y = transformed[config.INTERNAL_TARGET].astype(float)
    X = transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
    return transformed, _ridge_frame(X), y


def _model(X_train, model_name):
    categories = X_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [column for column in X_train.columns if column not in categories]
    processor = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categories),
    ])
    if model_name == "sqrt_ols":
        estimator = LinearRegression()
    elif model_name == "sqrt_ridge":
        estimator = Ridge(alpha=10.0)
    else:
        estimator = ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=10000)
    return Pipeline([("preprocessor", processor), ("model", estimator)])


def _run_model(X, y, model_name):
    store = {}
    fold_store = []
    for seed in SEEDS:
        prediction = np.zeros(len(y), dtype=float)
        splits, _ = validation.get_target_stratified_splits(X, y, random_state=seed)
        for fold, (train_idx, valid_idx) in enumerate(splits):
            model = _model(X.iloc[train_idx], model_name)
            model.fit(X.iloc[train_idx], np.sqrt(y.iloc[train_idx].to_numpy()))
            prediction[valid_idx] = np.square(model.predict(X.iloc[valid_idx]))
            fold_store.append({"model": model_name, "seed": seed, "fold": fold, "rmse": metrics.rmse(y.iloc[valid_idx], prediction[valid_idx])})
        store[seed] = prediction
    return store, pd.DataFrame(fold_store)


def _load_s05_oof(transformed):
    paths = sorted((config.ARTIFACTS_DIR / "winner_replication").glob("e04_challenger_oof_*.csv"))
    if not paths:
        raise FileNotFoundError("S05 E04 OOF files are required")
    return np.mean([pd.read_csv(path)["prediction"].to_numpy(float) for path in paths], axis=0)


def _optimize(pool, actual):
    names = list(pool)
    matrix = np.column_stack([pool[name] for name in names])
    objective = lambda weights: metrics.rmse(actual, matrix @ weights) / 1_000_000
    result = minimize(objective, np.full(len(names), 1 / len(names)), method="SLSQP", bounds=[(0, 1)] * len(names), constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1}, options={"maxiter": 1000, "ftol": 1e-8})
    weights = np.clip(result.x, 0, 1)
    weights /= weights.sum()
    return metrics.rmse(actual, matrix @ weights), dict(zip(names, weights))


def run(output_dir: Path = OUTPUT_DIR):
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    transformed, X, y = _load()
    actual = y.to_numpy(float)
    s05 = _load_s05_oof(transformed)
    s05_rmse = metrics.rmse(actual, s05)
    rows = []
    predictions = {"sqrt_ols": {}, "sqrt_ridge": {}, "sqrt_elasticnet": {}}
    fold_frames = []
    for model_name in predictions:
        predictions[model_name], folds = _run_model(X, y, model_name)
        fold_frames.append(folds)
        for seed in SEEDS:
            pred = predictions[model_name][seed]
            rows.append({"model": model_name, "seed": seed, "oof_rmse": metrics.rmse(actual, pred), "mean_fold_rmse": folds.loc[folds.seed == seed, "rmse"].mean(), "fold_rmse_std": folds.loc[folds.seed == seed, "rmse"].std(ddof=0), "mae": metrics.mae(actual, pred), "medae": metrics.medae(actual, pred), "bias": metrics.residual_bias(actual, pred), "prediction_std": np.std(pred)})
    pd.DataFrame(rows).to_csv(output_dir / "e05a_transformed_target_model_metrics.csv", index=False)
    pd.concat(fold_frames, ignore_index=True).to_csv(output_dir / "e05a_transformed_target_fold_metrics.csv", index=False)

    ensemble_rows = []
    for seed in SEEDS:
        pool = {"s05_champion": s05}
        for name in predictions:
            pool[name] = predictions[name][seed]
        score, weights = _optimize(pool, actual)
        ensemble_rows.append({"seed": seed, "s05_rmse": s05_rmse, "optimized_rmse": score, "delta_vs_s05": score - s05_rmse, **weights})
    ensemble = pd.DataFrame(ensemble_rows)
    ensemble.to_csv(output_dir / "e05a_transformed_diversity_ensemble.csv", index=False)
    decision = {
        "experiment": "E05A transformed-target diversity",
        "models": ["sqrt_OLS", "sqrt_Ridge", "sqrt_ElasticNet"],
        "seeds": list(SEEDS),
        "mean_delta_vs_s05": float(ensemble["delta_vs_s05"].mean()),
        "median_delta_vs_s05": float(ensemble["delta_vs_s05"].median()),
        "std_delta_vs_s05": float(ensemble["delta_vs_s05"].std(ddof=0)),
        "all_seeds_improved": bool((ensemble["delta_vs_s05"] < 0).all()),
        "promotion_threshold": PROMOTION_THRESHOLD,
        "carry_forward": bool(ensemble["delta_vs_s05"].mean() <= PROMOTION_THRESHOLD and (ensemble["delta_vs_s05"] < 0).all()),
        "s05_unchanged": True,
        "submission_generated": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    (output_dir / "e05a_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return ensemble, decision


if __name__ == "__main__":
    ensemble, decision = run()
    print(ensemble.to_string(index=False))
    print(json.dumps(decision, indent=2))
