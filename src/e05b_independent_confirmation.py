"""Independent confirmation of the frozen E05B Trial 21 CatBoost candidate."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, median_absolute_error

from main import _prepare_catboost_matrices, _prepare_model_matrices
from src import config, data, models, validation
from src.pipeline import FeaturePipeline
from src.wr01_confirmation import _ridge_frame, _ridge_pipeline

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "experiments"
SEEDS = (23, 67, 131)
WEIGHTS = {"catboost": 0.302, "ridge": 0.102, "elasticnet": 0.057, "ridge_wr01": 0.539}
TRIAL_21 = {
    "iterations": 2000,
    "learning_rate": 0.06786793161010113,
    "depth": 5,
    "l2_leaf_reg": 1.146473277599537,
    "random_strength": 0.9295775619837179,
    "bagging_temperature": 0.5673707254377677,
    "allow_writing_files": False,
    "verbose": False,
    "random_state": 42,
}


def _metrics(actual: np.ndarray, prediction: np.ndarray) -> dict:
    residual = actual - prediction
    top_n = max(1, int(np.ceil(len(actual) * 0.10)))
    order = np.argsort(actual)
    return {
        "rmse": float(np.sqrt(np.mean(residual**2))),
        "mae": float(mean_absolute_error(actual, prediction)),
        "medae": float(median_absolute_error(actual, prediction)),
        "bias": float(residual.mean()),
        "top10_rmse": float(np.sqrt(np.mean(residual[order[-top_n:]]**2))),
        "bottom90_rmse": float(np.sqrt(np.mean(residual[order[:-top_n]]**2))),
        "prediction_std": float(np.std(prediction)),
    }


def _load() -> tuple[pd.DataFrame, np.ndarray]:
    transformed = FeaturePipeline().fit_transform(data.load_train())
    target = config.INTERNAL_TARGET
    X = transformed.drop(columns=[target, config.INTERNAL_ID_COL], errors="ignore")
    return X, transformed[target].astype(float).to_numpy()


def _run_seed(X: pd.DataFrame, y: np.ndarray, seed: int) -> dict:
    numeric, _ = _prepare_model_matrices(X, X.copy())
    catboost_X, _ = _prepare_catboost_matrices(X, X.copy())
    cat_features = [
        index for index, dtype in enumerate(catboost_X.dtypes)
        if str(dtype) in {"object", "string", "category"}
    ]
    splits, _ = validation.get_target_stratified_splits(X, y, random_state=seed)
    predictions = {name: np.zeros(len(y), dtype=float) for name in WEIGHTS}
    for train_idx, valid_idx in splits:
        candidate = models.get_catboost(**TRIAL_21)
        candidate.fit(
            catboost_X.iloc[train_idx], y[train_idx],
            cat_features=cat_features, verbose=False,
        )
        predictions["catboost"][valid_idx] = candidate.predict(catboost_X.iloc[valid_idx])

        ridge = models.get_ridge(alpha=10.0)
        ridge.fit(numeric.iloc[train_idx], y[train_idx])
        predictions["ridge"][valid_idx] = ridge.predict(numeric.iloc[valid_idx])

        elasticnet = models.get_elasticnet(alpha=0.001, l1_ratio=0.5)
        elasticnet.fit(numeric.iloc[train_idx], y[train_idx])
        predictions["elasticnet"][valid_idx] = elasticnet.predict(numeric.iloc[valid_idx])

        wr01_train = _ridge_frame(X.iloc[train_idx])
        wr01_valid = _ridge_frame(X.iloc[valid_idx])
        wr01 = _ridge_pipeline(wr01_train)
        wr01.fit(wr01_train, np.sqrt(y[train_idx]))
        predictions["ridge_wr01"][valid_idx] = np.square(wr01.predict(wr01_valid))

    s05 = sum(WEIGHTS[name] * predictions[name] for name in WEIGHTS)
    candidate_blend = s05 + WEIGHTS["catboost"] * (predictions["catboost"] - predictions["catboost"])
    # S05 uses its frozen CatBoost V1; the independent candidate replaces only it.
    # The candidate prediction is already stored under the same component key.
    candidate_blend = (
        WEIGHTS["catboost"] * predictions["catboost"]
        + WEIGHTS["ridge"] * predictions["ridge"]
        + WEIGHTS["elasticnet"] * predictions["elasticnet"]
        + WEIGHTS["ridge_wr01"] * predictions["ridge_wr01"]
    )
    # Refit the frozen CatBoost V1 configuration separately for a fair substitution.
    # Trial 21 is the candidate; the S05 CatBoost component uses the project's
    # original 1000-tree V1 configuration.
    frozen = dict(TRIAL_21)
    frozen.update({"iterations": 1000, "learning_rate": 0.03, "depth": 6})
    frozen_predictions = np.zeros(len(y), dtype=float)
    for train_idx, valid_idx in splits:
        model = models.get_catboost(**frozen)
        model.fit(catboost_X.iloc[train_idx], y[train_idx], cat_features=cat_features, verbose=False)
        frozen_predictions[valid_idx] = model.predict(catboost_X.iloc[valid_idx])
    s05 = (
        WEIGHTS["catboost"] * frozen_predictions
        + WEIGHTS["ridge"] * predictions["ridge"]
        + WEIGHTS["elasticnet"] * predictions["elasticnet"]
        + WEIGHTS["ridge_wr01"] * predictions["ridge_wr01"]
    )
    s05_metrics = _metrics(y, s05)
    candidate_metrics = _metrics(y, candidate_blend)
    return {
        "row": {
            "seed": seed,
            "S05_RMSE": s05_metrics["rmse"],
            "E05B_RMSE": candidate_metrics["rmse"],
            "paired_delta": candidate_metrics["rmse"] - s05_metrics["rmse"],
            "CatBoost_candidate_RMSE": _metrics(y, predictions["catboost"])["rmse"],
            **{key: candidate_metrics[key] for key in ("mae", "medae", "bias", "top10_rmse", "bottom90_rmse", "prediction_std")},
        },
        "predictions": predictions,
    }


def run() -> dict:
    X, y = _load()
    rows = []
    for seed in SEEDS:
        rows.append(_run_seed(X, y, seed)["row"])
    results = pd.DataFrame(rows)
    results.to_csv(OUTPUT / "e05b_independent_confirmation.csv", index=False)
    mean_delta = float(results["paired_delta"].mean())
    improved = int((results["paired_delta"] <= -50_000.0).sum())
    strong = bool(mean_delta <= -100_000.0 and improved == 3)
    pass_gate = bool(mean_delta <= -50_000.0 and improved >= 2)
    decision = {
        "experiment": "E05B independent frozen-parameter confirmation",
        "trial": 21,
        "parameters": TRIAL_21,
        "seeds": list(SEEDS),
        "folds_per_seed": config.N_FOLDS,
        "mean_paired_delta": mean_delta,
        "seed_improvements": improved,
        "promotion_threshold_rupiah": -50_000.0,
        "confirmation_pass": pass_gate,
        "strong_promotion_candidate": strong,
        "submission_generated": False,
        "results_csv": str(OUTPUT / "e05b_independent_confirmation.csv"),
    }
    (OUTPUT / "e05b_independent_confirmation_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))