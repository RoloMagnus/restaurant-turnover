"""Calibration and final ensemble confirmation for the frozen OOF blend."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import SplineTransformer, StandardScaler
from sklearn.pipeline import make_pipeline

from src import config, data, features, metrics, models, validation
from src.pipeline import FeaturePipeline
from src.tail_probability_study import _ridge_oof
from main import _prepare_catboost_matrices


SEEDS = (17, 42, 101)
BLEND_WEIGHTS = {"catboost": 0.50, "ridge": 0.45, "elasticnet": 0.05}


def _load_frozen():
    path = config.ARTIFACTS_DIR / "oof" / "oof_all_models_20260826_021644.csv"
    oof = pd.read_csv(path)
    wide = oof.pivot(index="Registration Number", columns="model_name", values="prediction")
    actual = oof.drop_duplicates("Registration Number").set_index("Registration Number").loc[wide.index, "actual"].to_numpy(float)
    base = sum(weight * wide[name].to_numpy(float) for name, weight in BLEND_WEIGHTS.items())
    return oof, wide, actual, base


def _calibration_diagnostics(actual, prediction):
    slope_model = LinearRegression().fit(prediction.reshape(-1, 1), actual)
    return {
        "rmse": metrics.rmse(actual, prediction),
        "mae": metrics.mae(actual, prediction),
        "calibration_intercept": float(slope_model.intercept_),
        "calibration_slope": float(slope_model.coef_[0]),
        "target_sd": float(np.std(actual)),
        "prediction_sd": float(np.std(prediction)),
        "prediction_mean": float(np.mean(prediction)),
        "actual_mean": float(np.mean(actual)),
    }


def _deciles(actual, prediction):
    frame = pd.DataFrame({"actual": actual, "prediction": prediction})
    frame["prediction_decile"] = pd.qcut(frame["prediction"], q=10, labels=False, duplicates="drop") + 1
    rows = []
    for decile, group in frame.groupby("prediction_decile", observed=True):
        rows.append({
            "prediction_decile": int(decile),
            "n_rows": len(group),
            "prediction_mean": group["prediction"].mean(),
            "prediction_sd": group["prediction"].std(ddof=0),
            "actual_mean": group["actual"].mean(),
            "actual_sd": group["actual"].std(ddof=0),
            "mean_residual": (group["actual"] - group["prediction"]).mean(),
            "rmse": np.sqrt(np.mean((group["actual"] - group["prediction"]) ** 2)),
        })
    return pd.DataFrame(rows)


def _crossfit_calibration(actual, prediction, fold_ids, kind):
    corrected = np.zeros(len(actual), dtype=float)
    for fold in sorted(np.unique(fold_ids)):
        train = fold_ids != fold
        valid = fold_ids == fold
        if kind == "linear":
            model = LinearRegression()
            model.fit(prediction[train].reshape(-1, 1), actual[train])
            corrected[valid] = model.predict(prediction[valid].reshape(-1, 1))
        elif kind == "scale":
            denominator = float(np.dot(prediction[train], prediction[train]))
            scale = float(np.dot(actual[train], prediction[train]) / denominator) if denominator else 1.0
            corrected[valid] = scale * prediction[valid]
        elif kind == "spline":
            model = make_pipeline(
                SplineTransformer(n_knots=4, degree=2, knots="quantile"),
                Ridge(alpha=10.0),
            )
            model.fit(prediction[train].reshape(-1, 1), actual[train])
            corrected[valid] = model.predict(prediction[valid].reshape(-1, 1))
    return corrected


def _crossfit_q90_interaction(actual, base, q90, fold_ids):
    design = np.column_stack([base, q90, base * q90])
    corrected = np.zeros(len(actual), dtype=float)
    for fold in sorted(np.unique(fold_ids)):
        train = fold_ids != fold
        valid = fold_ids == fold
        model = Ridge(alpha=10.0)
        model.fit(design[train], actual[train])
        corrected[valid] = model.predict(design[valid])
    return corrected


def _crossfit_probability_residual(actual, base, probabilities, fold_ids):
    design = np.column_stack([probabilities["p_q90"], probabilities["p_q95"]])
    correction = np.zeros(len(actual), dtype=float)
    residual = actual - base
    for fold in sorted(np.unique(fold_ids)):
        train = fold_ids != fold
        valid = fold_ids == fold
        model = Ridge(alpha=10.0)
        model.fit(design[train], residual[train])
        correction[valid] = model.predict(design[valid])
    return base + correction


def _repeated_fixed_oof_confirmation(oof, actual, base):
    """Evaluate frozen predictions on repeated target-stratified partitions.

    This confirms split sensitivity of the frozen predictions; it does not retrain models.
    """
    rows = []
    reference = pd.DataFrame({"target": actual})
    for seed in SEEDS:
        splits, _ = validation.get_target_stratified_splits(reference, actual, random_state=seed)
        for fold, (_, valid) in enumerate(splits):
            rows.append({
                "seed": seed,
                "fold": fold,
                "n_valid": len(valid),
                "rmse": metrics.rmse(actual[valid], base[valid]),
                "mae": metrics.mae(actual[valid], base[valid]),
            })
    return pd.DataFrame(rows)


def _business_interaction_ablation(raw, transformed, y):
    X = transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
    base_prediction, base_folds = _ridge_oof(X, y, {}, include_interactions=False)
    enriched = features.add_ridge_interaction_features(X)
    interaction_prediction, interaction_folds = _ridge_oof(enriched, y, {}, include_interactions=True)
    return pd.DataFrame([
        {"experiment": "ridge_no_tail_probability_interactions", "oof_rmse": metrics.rmse(y, base_prediction), "mean_fold_rmse": base_folds["rmse"].mean()},
        {"experiment": "ridge_business_interactions_only", "oof_rmse": metrics.rmse(y, interaction_prediction), "mean_fold_rmse": interaction_folds["rmse"].mean()},
    ])


def _catboost_profile(transformed, y):
    X = transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
    X_cat, _ = _prepare_catboost_matrices(X, X.copy())
    rows = []
    for iterations in (5, 25):
        model = models.get_catboost(iterations=iterations, depth=4, learning_rate=0.05, thread_count=2)
        cat_features = [i for i, dtype in enumerate(X_cat.dtypes) if str(dtype) in {"object", "string", "category"}]
        start = time.perf_counter()
        model.fit(X_cat, y, cat_features=cat_features, verbose=False)
        rows.append({"iterations": iterations, "fit_seconds": time.perf_counter() - start, "n_rows": len(X_cat), "n_features": X_cat.shape[1]})
    return pd.DataFrame(rows)


def run(output_dir: Path | None = None) -> dict[str, Path]:
    output_dir = output_dir or config.EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    oof, wide, actual, base = _load_frozen()
    transformed = FeaturePipeline().fit_transform(data.load_train())
    y = transformed[config.INTERNAL_TARGET].astype(float)
    probabilities = pd.read_csv(output_dir / "tail_probability_oof_features.csv").set_index("Registration Number").loc[wide.index]

    # P1: repeated split sensitivity for the frozen blend.
    repeated = _repeated_fixed_oof_confirmation(oof, actual, base)
    repeated.to_csv(output_dir / "frozen_blend_repeated_cv_confirmation.csv", index=False)
    pd.DataFrame([{
        "protocol": "5-fold x 3-seed fixed-OOF confirmation",
        "seeds": ",".join(map(str, SEEDS)),
        "folds_per_seed": config.N_FOLDS,
        "mean_fold_rmse": repeated["rmse"].mean(),
        "fold_rmse_std": repeated["rmse"].std(ddof=0),
        "min_fold_rmse": repeated["rmse"].min(),
        "max_fold_rmse": repeated["rmse"].max(),
        "global_frozen_oof_rmse": metrics.rmse(actual, base),
        "retraining_performed": False,
    }]).to_csv(output_dir / "frozen_blend_confirmation_summary.csv", index=False)

    # P2: calibration diagnostics.
    diagnostics = pd.DataFrame([_calibration_diagnostics(actual, base)])
    diagnostics.to_csv(output_dir / "blend_calibration_diagnostics.csv", index=False)
    _deciles(actual, base).to_csv(output_dir / "blend_prediction_deciles.csv", index=False)

    # P3-P6: cross-fitted calibration candidates.
    fold_ids = validation.get_target_stratified_splits(pd.DataFrame({"target": actual}), actual, random_state=config.RANDOM_STATE)[0]
    fold_assignment = np.full(len(actual), -1, dtype=int)
    for fold, (_, valid) in enumerate(fold_ids):
        fold_assignment[valid] = fold
    candidates = [{"candidate": "frozen_blend", **_calibration_diagnostics(actual, base)}]
    calibrated_predictions = {}
    for kind in ("linear", "scale", "spline"):
        prediction = _crossfit_calibration(actual, base, fold_assignment, kind)
        calibrated_predictions[kind] = prediction
        candidates.append({"candidate": f"cross_fitted_{kind}", **_calibration_diagnostics(actual, prediction)})
    pd.DataFrame(candidates).to_csv(output_dir / "cross_fitted_calibration_comparison.csv", index=False)

    # P5: blend + Q90 interaction calibration.
    q90 = probabilities["p_q90"].to_numpy(float)
    q90_prediction = _crossfit_q90_interaction(actual, base, q90, fold_assignment)
    q90_model = Ridge(alpha=10.0).fit(np.column_stack([base, q90, base * q90]), actual)
    pd.DataFrame([{"candidate": "blend_plus_q90_interaction", "oof_rmse": metrics.rmse(actual, q90_prediction), "q90_coefficient_full_fit": q90_model.coef_[1], "base_q90_coefficient_full_fit": q90_model.coef_[2]}]).to_csv(output_dir / "blend_q90_interaction_calibration.csv", index=False)

    # P7: repeated residual correction confirmation.
    residual_rows = []
    residual = actual - base
    for seed in SEEDS:
        splits, _ = validation.get_target_stratified_splits(pd.DataFrame({"target": actual}), actual, random_state=seed)
        fold_assignment_seed = np.full(len(actual), -1, dtype=int)
        for fold, (_, valid) in enumerate(splits):
            fold_assignment_seed[valid] = fold
        corrected = _crossfit_probability_residual(actual, base, probabilities, fold_assignment_seed)
        residual_rows.append({"seed": seed, "corrected_rmse": metrics.rmse(actual, corrected), "base_rmse": metrics.rmse(actual, base), "delta_rmse": metrics.rmse(actual, corrected) - metrics.rmse(actual, base), "correction_bias": float(np.mean(corrected - base))})
    pd.DataFrame(residual_rows).to_csv(output_dir / "residual_correction_3seed_confirmation.csv", index=False)

    # P8: business interactions independent of tail probabilities.
    _business_interaction_ablation(data.load_train(), transformed, y).to_csv(output_dir / "business_interaction_ablation.csv", index=False)

    # P9: native CatBoost profile.
    _catboost_profile(transformed, y).to_csv(output_dir / "native_catboost_profile.csv", index=False)

    # P10: final ensemble iteration, selected by global OOF RMSE only.
    final_candidates = [{"candidate": "frozen_blend", "rmse": metrics.rmse(actual, base)}]
    for kind, prediction in calibrated_predictions.items():
        final_candidates.append({"candidate": f"cross_fitted_{kind}", "rmse": metrics.rmse(actual, prediction)})
    final_candidates.append({"candidate": "blend_plus_q90_interaction", "rmse": metrics.rmse(actual, q90_prediction)})
    final = pd.DataFrame(final_candidates).sort_values("rmse").reset_index(drop=True)
    final["promote"] = (final.index == 0) & final["candidate"].ne("frozen_blend")
    final.to_csv(output_dir / "final_ensemble_iteration.csv", index=False)

    return {
        "confirmation": output_dir / "frozen_blend_confirmation_summary.csv",
        "calibration": output_dir / "blend_calibration_diagnostics.csv",
        "deciles": output_dir / "blend_prediction_deciles.csv",
        "calibrations": output_dir / "cross_fitted_calibration_comparison.csv",
        "residual": output_dir / "residual_correction_3seed_confirmation.csv",
        "interactions": output_dir / "business_interaction_ablation.csv",
        "profile": output_dir / "native_catboost_profile.csv",
        "final": output_dir / "final_ensemble_iteration.csv",
    }


if __name__ == "__main__":
    for name, path in run().items():
        print(f"{name}: {path}")
