"""Genuine repeated-CV confirmation for WR01 sqrt-target Ridge."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import mean_absolute_error, median_absolute_error

from src import config, data, metrics, models, validation
from src.pipeline import FeaturePipeline
from main import _prepare_model_matrices

OUTPUT_DIR = config.ARTIFACTS_DIR / "winner_replication"
SEEDS = tuple(config.REPEATED_CV_SEEDS)
SQRT = "sqrt_inverse_square"


def _load():
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    target = config.INTERNAL_TARGET
    X = transformed.drop(columns=[target, config.INTERNAL_ID_COL], errors="ignore")
    y = transformed[target].astype(float)
    return transformed, X, y


def _ridge_pipeline(X_train):
    categories = X_train.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [column for column in X_train.columns if column not in categories]
    transformer = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]), categories),
    ])
    return Pipeline([("preprocessor", transformer), ("model", Ridge(alpha=10.0))])


def _ridge_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        values = result[column].astype("int64").astype(float)
        values[values < 0] = np.nan
        result[column] = values
    return result


def _fold_metrics(actual, prediction):
    residual = actual - prediction
    top_n = max(1, int(np.ceil(len(actual) * 0.10)))
    order = np.argsort(actual)
    return {
        "rmse": metrics.rmse(actual, prediction),
        "mae": float(mean_absolute_error(actual, prediction)),
        "medae": float(median_absolute_error(actual, prediction)),
        "bias": float(residual.mean()),
        "prediction_std": float(np.std(prediction)),
        "top10_rmse": metrics.rmse(actual[order[-top_n:]], prediction[order[-top_n:]]),
        "bottom90_rmse": metrics.rmse(actual[order[:-top_n]], prediction[order[:-top_n]]) if len(actual) > top_n else np.nan,
    }


def _run_seed(transformed, X, y, seed):
    numeric_X, _ = _prepare_model_matrices(X, X.copy())
    splits, _ = validation.get_target_stratified_splits(X, y, random_state=seed)
    raw_ridge_oof = np.zeros(len(y), dtype=float)
    wr01_ridge_oof = np.zeros(len(y), dtype=float)
    fold_rows = []
    for fold, (train_idx, valid_idx) in enumerate(splits):
        raw_ridge = models.get_ridge(alpha=10.0)
        raw_ridge.fit(numeric_X.iloc[train_idx], y.iloc[train_idx])
        raw_pred = raw_ridge.predict(numeric_X.iloc[valid_idx])

        wr01_train = _ridge_frame(X.iloc[train_idx])
        wr01_valid = _ridge_frame(X.iloc[valid_idx])
        wr01 = _ridge_pipeline(wr01_train)
        y_train_sqrt = np.sqrt(y.iloc[train_idx].to_numpy())
        wr01.fit(wr01_train, y_train_sqrt)
        sqrt_pred = wr01.predict(wr01_valid)
        wr01_pred = np.square(sqrt_pred)
        raw_ridge_oof[valid_idx] = raw_pred
        wr01_ridge_oof[valid_idx] = wr01_pred
        fold_rows.append({
            "seed": seed,
            "fold": fold,
            "raw_ridge_rmse": metrics.rmse(y.iloc[valid_idx], raw_pred),
            "wr01_ridge_rmse": metrics.rmse(y.iloc[valid_idx], wr01_pred),
        })
    return raw_ridge_oof, wr01_ridge_oof, pd.DataFrame(fold_rows)


def run(output_dir: Path = OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    transformed, X, y = _load()
    y_values = y.to_numpy(float)
    results = []
    fold_results = []
    predictions = {}
    started = time.perf_counter()
    for seed in SEEDS:
        raw_oof, wr01_oof, folds = _run_seed(transformed, X, y, seed)
        predictions[("raw_ridge", seed)] = raw_oof
        predictions[("wr01_ridge", seed)] = wr01_oof
        pd.DataFrame({
            "actual": y_values,
            "raw_ridge_prediction": raw_oof,
            "wr01_ridge_prediction": wr01_oof,
        }).to_csv(output_dir / f"wr01_oof_predictions_{seed}.csv", index=False)
        fold_results.append(folds)
        raw_metrics = _fold_metrics(y_values, raw_oof)
        wr01_metrics = _fold_metrics(y_values, wr01_oof)
        results.append({"seed": seed, "model": "frozen_raw_ridge", **raw_metrics})
        results.append({"seed": seed, "model": "WR01_ridge_sqrt", **wr01_metrics})
    summary = pd.DataFrame(results)
    summary.to_csv(output_dir / "wr01_confirmation_model_metrics.csv", index=False)
    pd.concat(fold_results, ignore_index=True).to_csv(output_dir / "wr01_confirmation_fold_metrics.csv", index=False)

    # Compare WR01 against raw Ridge. Frozen blend comparison uses the persisted
    # V1 component OOF predictions on the same row order as processed V1.
    oof_path = config.OOF_DIR / "oof_all_models_20260826_021644.csv"
    oof = pd.read_csv(oof_path)
    wide = oof.pivot(index="Registration Number", columns="model_name", values="prediction")
    ids = transformed[config.INTERNAL_ID_COL].to_numpy()
    frozen_blend = (
        0.50 * wide.loc[ids, "catboost"].to_numpy(float)
        + 0.45 * wide.loc[ids, "ridge"].to_numpy(float)
        + 0.05 * wide.loc[ids, "elasticnet"].to_numpy(float)
    )
    paired_rows = []
    for seed in SEEDS:
        wr01 = predictions[("wr01_ridge", seed)]
        raw = predictions[("raw_ridge", seed)]
        for model_name, control, challenger in [
            ("raw_ridge", raw, wr01),
            ("frozen_v1_blend", frozen_blend, wr01),
        ]:
            control_metrics = _fold_metrics(y_values, control)
            challenger_metrics = _fold_metrics(y_values, challenger)
            paired_rows.append({
                "seed": seed,
                "comparison": model_name,
                "frozen_ridge_rmse": control_metrics["rmse"] if model_name == "raw_ridge" else np.nan,
                "wr01_ridge_rmse": challenger_metrics["rmse"],
                "delta_vs_ridge": challenger_metrics["rmse"] - control_metrics["rmse"] if model_name == "raw_ridge" else np.nan,
                "frozen_blend_rmse": control_metrics["rmse"] if model_name == "frozen_v1_blend" else np.nan,
                "delta_vs_blend": challenger_metrics["rmse"] - control_metrics["rmse"] if model_name == "frozen_v1_blend" else np.nan,
                "mae": challenger_metrics["mae"],
                "medae": challenger_metrics["medae"],
                "bias": challenger_metrics["bias"],
                "prediction_std": challenger_metrics["prediction_std"],
                "top10_rmse": challenger_metrics["top10_rmse"],
                "bottom90_rmse": challenger_metrics["bottom90_rmse"],
            })
    paired = pd.DataFrame(paired_rows)
    paired.to_csv(output_dir / "wr01_confirmation_paired_results.csv", index=False)
    blend_deltas = paired[paired["comparison"] == "frozen_v1_blend"]["delta_vs_blend"]
    ridge_deltas = paired[paired["comparison"] == "raw_ridge"]["delta_vs_ridge"]
    decision = {
        "experiment": "WR01 Ridge sqrt target genuine confirmation",
        "seeds": list(SEEDS),
        "folds_per_seed": config.N_FOLDS,
        "sqrt_inverse_rule": "prediction_raw = square(model.predict(X))",
        "all_rmse_raw_scale": True,
        "mean_delta_vs_frozen_ridge": float(ridge_deltas.mean()),
        "mean_delta_vs_frozen_blend": float(blend_deltas.mean()),
        "median_delta_vs_frozen_blend": float(blend_deltas.median()),
        "std_delta_vs_frozen_blend": float(blend_deltas.std(ddof=0)),
        "all_seeds_improve_vs_frozen_blend": bool((blend_deltas < 0).all()),
        "promotion_threshold": -100_000.0,
        "promote": bool(blend_deltas.mean() <= -100_000 and (blend_deltas < 0).all()),
        "runtime_seconds": time.perf_counter() - started,
        "frozen_v1_unchanged": True,
        "submission_generated": False,
    }
    (output_dir / "wr01_confirmation_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


if __name__ == "__main__":
    import json
    print(json.dumps(run(), indent=2))
