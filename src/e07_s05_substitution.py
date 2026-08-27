"""E07 frozen-weight substitution check against the S05 ensemble."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, median_absolute_error
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from main import _prepare_catboost_matrices, _prepare_model_matrices
from src import config, data, models, validation
from src.pipeline import FeaturePipeline
from src.wr01_confirmation import _ridge_frame, _ridge_pipeline
from src.e07_external_city_family import (
    _build_external_city_table,
    _build_external_state_table,
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "experiments"
SEEDS = (17, 42, 101)
WEIGHTS = {
    "catboost_v1": 0.302,
    "ridge_v1": 0.102,
    "elasticnet_v1": 0.057,
    "ridge_wr01": 0.539,
}


def _metrics(actual: np.ndarray, prediction: np.ndarray) -> dict:
    residual = actual - prediction
    top_n = max(1, int(np.ceil(len(actual) * 0.10)))
    order = np.argsort(actual)
    bottom = order[:-top_n]
    return {
        "rmse": float(np.sqrt(np.mean((actual - prediction) ** 2))),
        "mae": float(mean_absolute_error(actual, prediction)),
        "medae": float(median_absolute_error(actual, prediction)),
        "bias": float(residual.mean()),
        "top10_rmse": float(np.sqrt(np.mean((actual[order[-top_n:]] - prediction[order[-top_n:]]) ** 2))),
        "bottom90_rmse": float(np.sqrt(np.mean((actual[bottom] - prediction[bottom]) ** 2))),
        "prediction_std": float(np.std(prediction)),
    }


def _load() -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, pd.DataFrame, list[str]]:
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    target = config.INTERNAL_TARGET
    X = transformed.drop(columns=[target, config.INTERNAL_ID_COL], errors="ignore")
    y = transformed[target].astype(float).to_numpy()
    city = _build_external_city_table()
    state = _build_external_state_table()
    ext = X[["primary_city", "state"]].drop_duplicates().merge(city, on="primary_city", how="left")
    ext = ext.merge(state, on="state", how="left")
    merged = X.merge(ext, on=["primary_city", "state"], how="left")
    candidates = [
        "city_population_2011", "city_households_2011", "log_city_population",
        "log_city_households", "household_size", "is_million_plus_city",
        "is_urban_agglomeration", "latitude", "longitude", "is_state_capital",
        "is_national_capital_region", "coastal_flag", "metro_flag",
        "million_plus_city_flag", "state_population", "state_urban_population",
        "state_urban_share", "state_population_density", "per_capita_nsdp", "gsdp",
        "nsdp", "log_per_capita_income", "log_state_gsdp", "log_population_density",
        "urban_income_proxy", "domestic_tourist_visits", "foreign_tourist_visits",
        "total_tourist_visits", "tourism_per_capita", "log_total_tourism",
    ]
    ext_cols = [column for column in candidates if column in merged.columns]
    return X, merged, y, transformed, ext_cols


def _run_seed(X: pd.DataFrame, merged: pd.DataFrame, y: np.ndarray, transformed: pd.DataFrame, ext_cols: list[str], seed: int) -> dict:
    numeric, _ = _prepare_model_matrices(X, X.copy())
    numeric_ext = merged.select_dtypes(include=[np.number]).drop(columns=[config.INTERNAL_TARGET], errors="ignore")
    numeric_ext, _ = _prepare_model_matrices(numeric_ext, numeric_ext.copy())
    cat, _ = _prepare_catboost_matrices(X, X.copy())
    cat_features = [
        index
        for index, dtype in enumerate(cat.dtypes)
        if str(dtype) in {"object", "string", "category"}
    ]
    splits, _ = validation.get_target_stratified_splits(X, y, random_state=seed)
    predictions = {name: np.zeros(len(y), dtype=float) for name in (*WEIGHTS, "e07_external")}
    for train_idx, valid_idx in splits:
        catboost = models.get_catboost(iterations=1000, random_state=seed, thread_count=4, verbose=False)
        catboost.fit(cat.iloc[train_idx], y[train_idx], cat_features=cat_features, verbose=False)
        predictions["catboost_v1"][valid_idx] = catboost.predict(cat.iloc[valid_idx])

        ridge = models.get_ridge(alpha=10.0)
        ridge.fit(numeric.iloc[train_idx], y[train_idx])
        predictions["ridge_v1"][valid_idx] = ridge.predict(numeric.iloc[valid_idx])

        elastic = models.get_elasticnet(alpha=0.001, l1_ratio=0.5)
        elastic.fit(numeric.iloc[train_idx], y[train_idx])
        predictions["elasticnet_v1"][valid_idx] = elastic.predict(numeric.iloc[valid_idx])

        wr01_train = _ridge_frame(X.iloc[train_idx])
        wr01_valid = _ridge_frame(X.iloc[valid_idx])
        wr01 = _ridge_pipeline(wr01_train)
        wr01.fit(wr01_train, np.sqrt(y[train_idx]))
        predictions["ridge_wr01"][valid_idx] = np.square(wr01.predict(wr01_valid))

        external = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
        external.fit(numeric_ext.iloc[train_idx], y[train_idx])
        predictions["e07_external"][valid_idx] = external.predict(numeric_ext.iloc[valid_idx])

    s05 = sum(WEIGHTS[name] * predictions[name] for name in WEIGHTS)
    e07 = s05 - WEIGHTS["ridge_v1"] * predictions["ridge_v1"] + WEIGHTS["ridge_v1"] * predictions["e07_external"]
    s05_metrics = _metrics(y, s05)
    e07_metrics = _metrics(y, e07)
    row = {"seed": seed, "S05_rmse": s05_metrics["rmse"], "S05_E07_fixed_rmse": e07_metrics["rmse"], "paired_delta": e07_metrics["rmse"] - s05_metrics["rmse"]}
    for key in ("mae", "medae", "bias", "top10_rmse", "bottom90_rmse", "prediction_std"):
        row[key] = e07_metrics[key]
    return row, predictions


def run() -> dict:
    X, merged, y, transformed, ext_cols = _load()
    rows = []
    for seed in SEEDS:
        row, _ = _run_seed(X, merged, y, transformed, ext_cols, seed)
        rows.append(row)
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / "e07_s05_fixed_substitution.csv", index=False)
    mean_delta = float(results["paired_delta"].mean())
    improved = int((results["paired_delta"] <= -50_000.0).sum())
    decision = {
        "experiment": "E07 S05 frozen-weight substitution",
        "replaced_component": "ridge_v1",
        "weights": WEIGHTS,
        "seeds": list(SEEDS),
        "mean_paired_delta": mean_delta,
        "seed_improvements": improved,
        "promotion_threshold_rupiah": -50_000.0,
        "substitution_pass": bool(mean_delta <= -50_000.0 and improved >= 2),
        "strong_promotion": bool(mean_delta <= -100_000.0 and improved == 3),
        "results_csv": str(OUTPUT / "e07_s05_fixed_substitution.csv"),
        "submission_generated": False,
    }
    (OUTPUT / "e07_s05_substitution_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))