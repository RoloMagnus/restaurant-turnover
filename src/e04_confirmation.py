"""Independent frozen-weight confirmation for the WR01 four-model challenger."""
from __future__ import annotations

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, median_absolute_error

from src import config, data, metrics, models, validation
from src.pipeline import FeaturePipeline
from src.wr01_confirmation import _ridge_frame, _ridge_pipeline
from main import _prepare_catboost_matrices, _prepare_model_matrices

OUTPUT_DIR = config.ARTIFACTS_DIR / "winner_replication"
NEW_SEEDS = (7, 83, 211)
FROZEN_WEIGHTS = {
    "catboost_v1": 0.302,
    "ridge_v1": 0.102,
    "elasticnet_v1": 0.057,
    "ridge_wr01": 0.539,
}


def _load():
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    y = transformed[config.INTERNAL_TARGET].astype(float)
    X = transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
    return raw, transformed, X, y


def _fit_catboost(X_train, y_train, X_valid, seed):
    model = models.get_catboost(
        iterations=2000,
        learning_rate=0.03,
        depth=6,
        random_state=seed,
        thread_count=2,
        allow_writing_files=False,
    )
    cat_features = [i for i, dtype in enumerate(X_train.dtypes) if str(dtype) in {"object", "string", "category"}]
    model.fit(X_train, y_train, cat_features=cat_features, verbose=False)
    return model.predict(X_valid)


def _fit_numeric(model, X_train, y_train, X_valid):
    model.fit(X_train, y_train)
    return model.predict(X_valid)


def _run_seed(transformed, X, y, seed):
    y_values = y.to_numpy(float)
    X_cat, _ = _prepare_catboost_matrices(X, X.copy())
    X_num, _ = _prepare_model_matrices(X, X.copy())
    splits, _ = validation.get_target_stratified_splits(X, y, random_state=seed)
    predictions = {name: np.zeros(len(y), dtype=float) for name in FROZEN_WEIGHTS}
    fold_rows = []
    for fold, (train_idx, valid_idx) in enumerate(splits):
        y_train = y.iloc[train_idx].to_numpy(float)
        y_valid = y.iloc[valid_idx].to_numpy(float)
        cat_pred = _fit_catboost(X_cat.iloc[train_idx], y_train, X_cat.iloc[valid_idx], seed)
        ridge_model = models.get_ridge(alpha=10.0)
        ridge_pred = _fit_numeric(ridge_model, X_num.iloc[train_idx], y_train, X_num.iloc[valid_idx])
        elastic_model = models.get_elasticnet(alpha=0.1, l1_ratio=0.2, max_iter=10000)
        elastic_pred = _fit_numeric(elastic_model, X_num.iloc[train_idx], y_train, X_num.iloc[valid_idx])
        wr01_model = _ridge_pipeline(_ridge_frame(X.iloc[train_idx]))
        wr01_model.fit(_ridge_frame(X.iloc[train_idx]), np.sqrt(y_train))
        wr01_pred = np.square(wr01_model.predict(_ridge_frame(X.iloc[valid_idx])))
        predictions["catboost_v1"][valid_idx] = cat_pred
        predictions["ridge_v1"][valid_idx] = ridge_pred
        predictions["elasticnet_v1"][valid_idx] = elastic_pred
        predictions["ridge_wr01"][valid_idx] = wr01_pred
        frozen_blend = sum(FROZEN_WEIGHTS[name] * predictions[name][valid_idx] for name in FROZEN_WEIGHTS)
        fold_rows.append({
            "seed": seed,
            "fold": fold,
            "frozen_weighted_blend_rmse": metrics.rmse(y_valid, frozen_blend),
            "catboost_rmse": metrics.rmse(y_valid, cat_pred),
            "ridge_rmse": metrics.rmse(y_valid, ridge_pred),
            "elasticnet_rmse": metrics.rmse(y_valid, elastic_pred),
            "wr01_ridge_rmse": metrics.rmse(y_valid, wr01_pred),
            "n_valid": len(valid_idx),
        })
    blend = sum(FROZEN_WEIGHTS[name] * predictions[name] for name in FROZEN_WEIGHTS)
    return predictions, blend, pd.DataFrame(fold_rows)


def _diagnostics(actual, prediction):
    residual = actual - prediction
    order = np.argsort(actual)
    top_n = max(1, int(np.ceil(len(actual) * 0.10)))
    return {
        "global_oof_rmse": metrics.rmse(actual, prediction),
        "mae": float(mean_absolute_error(actual, prediction)),
        "medae": float(median_absolute_error(actual, prediction)),
        "bias": float(residual.mean()),
        "prediction_std": float(np.std(prediction)),
        "target_std": float(np.std(actual)),
        "top10_rmse": metrics.rmse(actual[order[-top_n:]], prediction[order[-top_n:]]),
        "bottom90_rmse": metrics.rmse(actual[order[:-top_n]], prediction[order[:-top_n]]) if len(actual) > top_n else np.nan,
    }


def run(output_dir: Path = OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    _, transformed, X, y = _load()
    actual = y.to_numpy(float)
    frozen_oof = pd.read_csv(config.OOF_DIR / "oof_all_models_20260826_021644.csv")
    frozen_wide = frozen_oof.pivot(index="Registration Number", columns="model_name", values="prediction").loc[transformed[config.INTERNAL_ID_COL].to_numpy()]
    control_prediction = (
        0.50 * frozen_wide["catboost"].to_numpy(float)
        + 0.45 * frozen_wide["ridge"].to_numpy(float)
        + 0.05 * frozen_wide["elasticnet"].to_numpy(float)
    )
    rows = []
    fold_frames = []
    for seed in NEW_SEEDS:
        started = time.perf_counter()
        component_predictions, challenger_prediction, folds = _run_seed(transformed, X, y, seed)
        elapsed = time.perf_counter() - started
        control_metrics = _diagnostics(actual, control_prediction)
        challenger_metrics = _diagnostics(actual, challenger_prediction)
        rows.append({
            "seed": seed,
            "control_rmse": control_metrics["global_oof_rmse"],
            "challenger_rmse": challenger_metrics["global_oof_rmse"],
            "paired_delta_rmse": challenger_metrics["global_oof_rmse"] - control_metrics["global_oof_rmse"],
            "mae": challenger_metrics["mae"],
            "medae": challenger_metrics["medae"],
            "bias": challenger_metrics["bias"],
            "prediction_std": challenger_metrics["prediction_std"],
            "target_std": challenger_metrics["target_std"],
            "top10_rmse": challenger_metrics["top10_rmse"],
            "bottom90_rmse": challenger_metrics["bottom90_rmse"],
            "runtime_seconds": elapsed,
        })
        folds.to_csv(output_dir / f"e04_seed_{seed}_fold_metrics.csv", index=False)
        fold_frames.append(folds)
        pd.DataFrame({"actual": actual, "prediction": challenger_prediction, **component_predictions}).to_csv(
            output_dir / f"e04_challenger_oof_{seed}.csv", index=False
        )
    report = pd.DataFrame(rows)
    report.to_csv(output_dir / "e04_frozen_weight_confirmation.csv", index=False)
    decision = {
        "experiment": "E04 independent frozen-weight WR01 ensemble confirmation",
        "weights": FROZEN_WEIGHTS,
        "new_seeds": list(NEW_SEEDS),
        "folds_per_seed": config.N_FOLDS,
        "mean_paired_delta_rmse": float(report["paired_delta_rmse"].mean()),
        "median_paired_delta_rmse": float(report["paired_delta_rmse"].median()),
        "std_paired_delta_rmse": float(report["paired_delta_rmse"].std(ddof=0)),
        "all_seeds_improved": bool((report["paired_delta_rmse"] < 0).all()),
        "promotion_threshold": -100_000.0,
        "promote_to_S02_candidate": bool(report["paired_delta_rmse"].mean() <= -100_000 and (report["paired_delta_rmse"] < 0).all()),
        "oof_weight_optimization_repeated": False,
        "submission_generated": False,
    }
    (output_dir / "e04_frozen_weight_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return report, decision


if __name__ == "__main__":
    report, decision = run()
    print(report.to_string(index=False))
    print(json.dumps(decision, indent=2))
