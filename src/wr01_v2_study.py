"""Focused WR01 V2 feature and regularization study against Champion V2."""
from __future__ import annotations

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from src import config, data, features, metrics, validation
from src.pipeline import FeaturePipeline

OUTPUT_DIR = config.EXPERIMENTS_DIR
SEEDS = tuple(config.REPEATED_CV_SEEDS)
ALPHAS = (0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000)
VARIANTS = ("WR01_BASE", "WR01_FB_IG", "WR01_AGE", "WR01_TIERS", "WR01_MEDIA", "WR01_CITY_LEVEL")


def _load():
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    y = transformed[config.INTERNAL_TARGET].astype(float)
    X = transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
    return transformed, X, y


def _variant(X: pd.DataFrame, name: str) -> pd.DataFrame:
    result = X.copy()
    if name in {"WR01_FB_IG", "WR01_MEDIA"}:
        result["facebook_popularity_transformed"] = pd.to_numeric(result["facebook_popularity_quotient"], errors="coerce").clip(lower=0) ** 2
        result["instagram_popularity_transformed"] = pd.to_numeric(result["instagram_popularity_quotient"], errors="coerce").clip(lower=0) ** 2
    if name in {"WR01_AGE"}:
        result["years_since_opened_transformed"] = np.log1p(pd.to_numeric(result["restaurant_age_years"], errors="coerce").clip(lower=0))
    if name in {"WR01_TIERS", "WR01_CITY_LEVEL"}:
        result["restaurant_tier_transformed"] = np.sqrt(pd.to_numeric(result["restaurant_tier"], errors="coerce").clip(lower=0))
        result["restaurant_city_tier_transformed"] = np.sqrt(pd.to_numeric(result["restaurant_city_tier"], errors="coerce").clip(lower=0))
    if name == "WR01_MEDIA":
        result["media_popularity"] = result[["facebook_popularity_transformed", "instagram_popularity_transformed"]].mean(axis=1)
    if name == "WR01_CITY_LEVEL":
        result["restaurant_city_level"] = result[["restaurant_tier_transformed", "restaurant_city_tier_transformed"]].mean(axis=1)
    return result


def _frame(X: pd.DataFrame) -> pd.DataFrame:
    result = X.copy()
    for column in result.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        values = result[column].astype("int64").astype(float)
        values[values < 0] = np.nan
        result[column] = values
    return result


def _model(X_train: pd.DataFrame, model_name: str, alpha: float):
    categories = X_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [column for column in X_train.columns if column not in categories]
    processor = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), categories),
    ])
    estimator = Ridge(alpha=alpha) if model_name == "ridge" else ElasticNet(alpha=alpha, l1_ratio=0.2, max_iter=10000)
    return Pipeline([("preprocessor", processor), ("model", estimator)])


def _run_variant(X, y, name, model_name, alpha):
    X_variant = _frame(_variant(X, name))
    predictions = {seed: np.zeros(len(y), dtype=float) for seed in SEEDS}
    rows = []
    for seed in SEEDS:
        splits, _ = validation.get_target_stratified_splits(X_variant, y, random_state=seed)
        for fold, (train_idx, valid_idx) in enumerate(splits):
            model = _model(X_variant.iloc[train_idx], model_name, alpha)
            model.fit(X_variant.iloc[train_idx], np.sqrt(y.iloc[train_idx].to_numpy()))
            predictions[seed][valid_idx] = np.square(model.predict(X_variant.iloc[valid_idx]))
            rows.append({"seed": seed, "fold": fold, "rmse": metrics.rmse(y.iloc[valid_idx], predictions[seed][valid_idx])})
    return predictions, pd.DataFrame(rows)


def _load_frozen_oof(transformed):
    oof = pd.read_csv(config.OOF_DIR / "oof_all_models_20260826_021644.csv")
    ids = transformed[config.INTERNAL_ID_COL].to_numpy()
    wide = oof.pivot(index="Registration Number", columns="model_name", values="prediction").loc[ids]
    return wide


def _load_s05_oof_reference(transformed, y):
    predictions = []
    e04_paths = sorted((config.ARTIFACTS_DIR / "winner_replication").glob("e04_challenger_oof_*.csv"))
    if not e04_paths:
        raise FileNotFoundError("Genuine E04 challenger OOF files are required for S05 comparison")
    for path in e04_paths:
        frame = pd.read_csv(path)
        predictions.append(frame["prediction"].to_numpy(float))
    return np.mean(np.column_stack(predictions), axis=1)


def run(output_dir: Path = OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    transformed, X, y = _load()
    results = []
    prediction_store = {}
    started = time.perf_counter()

    for variant in VARIANTS:
        predictions, folds = _run_variant(X, y, variant, "ridge", 10.0)
        for seed in SEEDS:
            result = predictions[seed]
            results.append({"experiment": variant, "model": "sqrt_ridge", "alpha": 10.0, "seed": seed, "oof_rmse": metrics.rmse(y, result), "mean_fold_rmse": folds.loc[folds.seed == seed, "rmse"].mean(), "fold_rmse_std": folds.loc[folds.seed == seed, "rmse"].std(ddof=0)})
        prediction_store[variant] = predictions

    for alpha in ALPHAS:
        predictions, folds = _run_variant(X, y, "WR01_BASE", "ridge", alpha)
        for seed in SEEDS:
            results.append({"experiment": "WR01_ALPHA", "model": "sqrt_ridge", "alpha": alpha, "seed": seed, "oof_rmse": metrics.rmse(y, predictions[seed]), "mean_fold_rmse": folds.loc[folds.seed == seed, "rmse"].mean(), "fold_rmse_std": folds.loc[folds.seed == seed, "rmse"].std(ddof=0)})
        prediction_store[f"alpha_{alpha}"] = predictions

    predictions, folds = _run_variant(X, y, "WR01_BASE", "elasticnet", 0.1)
    for seed in SEEDS:
        results.append({"experiment": "WR01_BASE", "model": "sqrt_elasticnet", "alpha": 0.1, "seed": seed, "oof_rmse": metrics.rmse(y, predictions[seed]), "mean_fold_rmse": folds.loc[folds.seed == seed, "rmse"].mean(), "fold_rmse_std": folds.loc[folds.seed == seed, "rmse"].std(ddof=0)})
    prediction_store["sqrt_elasticnet"] = predictions

    report = pd.DataFrame(results)
    report.to_csv(output_dir / "wr01_v2_feature_alpha_results.csv", index=False)
    aggregate = report.groupby(["experiment", "model", "alpha"], as_index=False).agg(mean_oof_rmse=("oof_rmse", "mean"), mean_fold_rmse=("mean_fold_rmse", "mean"), fold_rmse_std=("fold_rmse_std", "mean"))
    aggregate.to_csv(output_dir / "wr01_v2_feature_alpha_summary.csv", index=False)

    best_key = aggregate.sort_values("mean_oof_rmse").iloc[0]
    if best_key["experiment"] == "WR01_ALPHA":
        best_predictions = prediction_store[f"alpha_{best_key['alpha']}"]
    else:
        best_predictions = prediction_store[best_key["experiment"]]
    best_oof = np.mean(np.column_stack([best_predictions[seed] for seed in SEEDS]), axis=1)
    pd.DataFrame({"Registration Number": transformed[config.INTERNAL_ID_COL], "actual": y, "wr01_v2_prediction": best_oof}).to_csv(output_dir / "wr01_v2_best_oof.csv", index=False)

    frozen = _load_s05_oof_reference(transformed, y)
    candidates = {"champion_v2_s05_reference": frozen, "best_wr01_v2_component": best_oof}
    for weight in np.linspace(0, 1, 21):
        candidate = (1 - weight) * frozen + weight * best_oof
        candidates[f"frozen_s05_plus_wr01_weight_{weight:.2f}"] = candidate
    ensemble_rows = [{"candidate": name, "rmse": metrics.rmse(y, prediction), "delta_vs_s05_reference": metrics.rmse(y, prediction) - metrics.rmse(y, frozen)} for name, prediction in candidates.items()]
    pd.DataFrame(ensemble_rows).sort_values("rmse").to_csv(output_dir / "wr01_v2_ensemble_iteration.csv", index=False)

    decision = {
        "champion_v2_reference": "S05_E04",
        "best_wr01_experiment": best_key.to_dict(),
        "frozen_s05_oof_rmse": metrics.rmse(y, frozen),
        "best_ensemble_oof_rmse": min(row["rmse"] for row in ensemble_rows),
        "best_ensemble_delta_vs_s05": min(row["delta_vs_s05_reference"] for row in ensemble_rows),
        "promotion_threshold": -50_000.0,
        "promote": bool(min(row["delta_vs_s05_reference"] for row in ensemble_rows) <= -50_000.0),
        "submission_generated": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    (output_dir / "wr01_v2_decision.json").write_text(json.dumps(decision, indent=2, default=str), encoding="utf-8")
    return decision


if __name__ == "__main__":
    print(json.dumps(run(), indent=2, default=str))
