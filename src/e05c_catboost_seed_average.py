"""E05C: CatBoost seed averaging with frozen S05 weights."""
from __future__ import annotations

from pathlib import Path
import json
import time

import numpy as np
import pandas as pd

from src import config, data, metrics, models, validation
from src.pipeline import FeaturePipeline
from main import _prepare_catboost_matrices

OUTPUT_DIR = config.EXPERIMENTS_DIR
OUTER_SEEDS = (7, 83, 211)
CATBOOST_SEEDS = (17, 42, 101)
WEIGHTS = {
    "catboost": 0.302,
    "ridge": 0.102,
    "elasticnet": 0.057,
    "ridge_wr01": 0.539,
}


def _load():
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    y = transformed[config.INTERNAL_TARGET].astype(float)
    X = transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
    return transformed, X, y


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


def _diagnostics(actual, prediction):
    residual = actual - prediction
    order = np.argsort(actual)
    top_n = max(1, int(np.ceil(len(actual) * 0.10)))
    return {
        "rmse": metrics.rmse(actual, prediction),
        "mae": metrics.mae(actual, prediction),
        "medae": metrics.medae(actual, prediction),
        "bias": metrics.residual_bias(actual, prediction),
        "prediction_std": float(np.std(prediction)),
        "top10_rmse": metrics.rmse(actual[order[-top_n:]], prediction[order[-top_n:]]),
        "bottom90_rmse": metrics.rmse(actual[order[:-top_n]], prediction[order[:-top_n]]),
    }


def run(output_dir: Path = OUTPUT_DIR):
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    transformed, X, y = _load()
    actual = y.to_numpy(float)
    X_cat, _ = _prepare_catboost_matrices(X, X.copy())
    rows = []
    fold_rows = []

    for outer_seed in OUTER_SEEDS:
        splits, _ = validation.get_target_stratified_splits(X, y, random_state=outer_seed)
        cat_predictions = {seed: np.zeros(len(y), dtype=float) for seed in CATBOOST_SEEDS}
        for fold, (train_idx, valid_idx) in enumerate(splits):
            y_train = y.iloc[train_idx].to_numpy(float)
            y_valid = y.iloc[valid_idx].to_numpy(float)
            for cat_seed in CATBOOST_SEEDS:
                cat_predictions[cat_seed][valid_idx] = _fit_catboost(
                    X_cat.iloc[train_idx], y_train, X_cat.iloc[valid_idx], cat_seed
                )
            cat_avg = np.mean(
                [cat_predictions[seed][valid_idx] for seed in CATBOOST_SEEDS], axis=0
            )
            fold_rows.append({
                "outer_seed": outer_seed,
                "fold": fold,
                "catboost_single_42_rmse": metrics.rmse(y_valid, cat_predictions[42][valid_idx]),
                "catboost_average_rmse": metrics.rmse(y_valid, cat_avg),
            })

        e04_path = config.ARTIFACTS_DIR / "winner_replication" / f"e04_challenger_oof_{outer_seed}.csv"
        e04 = pd.read_csv(e04_path)
        fixed_components = {
            "ridge": e04["ridge_v1"].to_numpy(float),
            "elasticnet": e04["elasticnet_v1"].to_numpy(float),
            "ridge_wr01": e04["ridge_wr01"].to_numpy(float),
        }
        s05 = e04["prediction"].to_numpy(float)
        cat_avg = np.mean([cat_predictions[seed] for seed in CATBOOST_SEEDS], axis=0)
        seedavg = (
            WEIGHTS["catboost"] * cat_avg
            + WEIGHTS["ridge"] * fixed_components["ridge"]
            + WEIGHTS["elasticnet"] * fixed_components["elasticnet"]
            + WEIGHTS["ridge_wr01"] * fixed_components["ridge_wr01"]
        )
        cat_single = e04["catboost_v1"].to_numpy(float)
        row = {
            "outer_seed": outer_seed,
            "s05_rmse": metrics.rmse(actual, s05),
            "s05_seedavg_rmse": metrics.rmse(actual, seedavg),
            "paired_delta": metrics.rmse(actual, seedavg) - metrics.rmse(actual, s05),
            "catboost_single_rmse": metrics.rmse(actual, cat_single),
            "catboost_average_rmse": metrics.rmse(actual, cat_avg),
            "residual_corr_catavg_wr01": np.corrcoef(actual - cat_avg, actual - fixed_components["ridge_wr01"])[0, 1],
            "residual_corr_catavg_ridge": np.corrcoef(actual - cat_avg, actual - fixed_components["ridge"])[0, 1],
            **{f"seedavg_{key}": value for key, value in _diagnostics(actual, seedavg).items()},
        }
        rows.append(row)
        pd.DataFrame({"actual": actual, "s05": s05, "catboost_single_42": cat_single, "catboost_avg": cat_avg, "s05_seedavg": seedavg}).to_csv(output_dir / f"e05c_oof_{outer_seed}.csv", index=False)

    report = pd.DataFrame(rows)
    report.to_csv(output_dir / "e05c_catboost_seed_average.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(output_dir / "e05c_catboost_seed_average_folds.csv", index=False)
    decision = {
        "experiment": "E05C CatBoost seed averaging",
        "outer_seeds": list(OUTER_SEEDS),
        "catboost_seeds": list(CATBOOST_SEEDS),
        "weights_frozen": WEIGHTS,
        "mean_paired_delta": float(report["paired_delta"].mean()),
        "median_paired_delta": float(report["paired_delta"].median()),
        "std_paired_delta": float(report["paired_delta"].std(ddof=0)),
        "all_seeds_improved": bool((report["paired_delta"] < 0).all()),
        "promotion_threshold": -50_000.0,
        "promote": bool(report["paired_delta"].mean() <= -50_000 and (report["paired_delta"] < 0).all()),
        "submission_generated": False,
        "runtime_seconds": time.perf_counter() - started,
    }
    (output_dir / "e05c_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return report, decision


if __name__ == "__main__":
    report, decision = run()
    print(report.to_string(index=False))
    print(json.dumps(decision, indent=2))
