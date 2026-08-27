"""Leakage-safe tail probability feature and residual correction study."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import make_pipeline

from src import config, data, features, metrics, models, validation
from src.pipeline import FeaturePipeline
from main import _prepare_model_matrices


def _nested_tail_probabilities(X: pd.DataFrame, y: pd.Series, thresholds: dict[str, float]):
    """Create outer-OOF probabilities with inner OOF probabilities for outer training rows."""
    outer_splits, _ = validation.get_target_stratified_splits(X, y, random_state=config.RANDOM_STATE)
    probabilities = {name: np.zeros(len(y), dtype=float) for name in thresholds}
    fold_ids = np.full(len(y), -1, dtype=int)

    for outer_fold, (outer_train, outer_valid) in enumerate(outer_splits):
        X_outer = X.iloc[outer_train]
        y_outer = y.iloc[outer_train]
        inner_splits, _ = validation.get_target_stratified_splits(
            X_outer, y_outer, random_state=config.RANDOM_STATE + outer_fold + 1
        )
        for name, threshold in thresholds.items():
            labels_outer = (y_outer.to_numpy() >= threshold).astype(int)
            train_probability = np.zeros(len(outer_train), dtype=float)
            train_hits = np.zeros(len(outer_train), dtype=int)
            for inner_train, inner_valid in inner_splits:
                classifier = models.get_extratrees_classifier(
                    n_estimators=50, max_depth=10, random_state=config.RANDOM_STATE + outer_fold
                )
                classifier.fit(X_outer.iloc[inner_train], labels_outer[inner_train])
                train_probability[inner_valid] += classifier.predict_proba(X_outer.iloc[inner_valid])[:, 1]
                train_hits[inner_valid] += 1
            probabilities[name][outer_train] = train_probability / np.maximum(train_hits, 1)

            classifier = models.get_extratrees_classifier(
                n_estimators=50, max_depth=10, random_state=config.RANDOM_STATE + outer_fold
            )
            classifier.fit(X_outer, labels_outer)
            probabilities[name][outer_valid] = classifier.predict_proba(X.iloc[outer_valid])[:, 1]
        fold_ids[outer_valid] = outer_fold
    return probabilities, fold_ids


def _ridge_oof(X: pd.DataFrame, y: pd.Series, probabilities: dict[str, np.ndarray], include_interactions: bool):
    enriched = features.add_ridge_interaction_features(X) if include_interactions else X.copy()
    datetime_columns = enriched.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    for column in datetime_columns:
        values = enriched[column].astype("int64").astype(float)
        values[values < 0] = np.nan
        enriched[column] = values
    for name, values in probabilities.items():
        enriched[f"{name}_prob"] = values
        enriched[f"{name}_prob_sq"] = values ** 2
    if "p_q90_prob" in enriched and "social_mean" in enriched:
        enriched["p_q90_x_social_mean"] = enriched["p_q90_prob"] * pd.to_numeric(enriched["social_mean"], errors="coerce")
    if "p_q90_prob" in enriched and "restaurant_tier" in enriched:
        enriched["p_q90_x_restaurant_tier"] = enriched["p_q90_prob"] * pd.to_numeric(enriched["restaurant_tier"], errors="coerce")
    if "p_q95_prob" in enriched and "social_mean" in enriched:
        enriched["p_q95_x_social_mean"] = enriched["p_q95_prob"] * pd.to_numeric(enriched["social_mean"], errors="coerce")

    outer_splits, _ = validation.get_target_stratified_splits(enriched, y, random_state=config.RANDOM_STATE)
    predictions = np.zeros(len(y), dtype=float)
    fold_rows = []
    for fold, (train_idx, valid_idx) in enumerate(outer_splits):
        train_part = enriched.iloc[train_idx]
        valid_part = enriched.iloc[valid_idx]
        categorical = train_part.select_dtypes(include=["object", "string", "category"]).columns.tolist()
        numeric = [column for column in train_part.columns if column not in categorical]
        transformer = ColumnTransformer(
            [
                ("numeric", make_pipeline(StandardScaler()), numeric),
                ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical),
            ],
            remainder="drop",
        )
        model = make_pipeline(transformer, Ridge(alpha=10.0))
        model.fit(train_part, y.iloc[train_idx])
        predictions[valid_idx] = model.predict(valid_part)
        fold_rows.append({"fold": fold, "rmse": metrics.rmse(y.iloc[valid_idx], predictions[valid_idx])})
    return predictions, pd.DataFrame(fold_rows)


def _lift_table(labels, probabilities, name):
    order = np.argsort(-probabilities)
    n = max(1, int(np.ceil(len(labels) * 0.10)))
    top_labels = labels[order[:n]]
    base_rate = labels.mean()
    return {
        "tail_definition": name,
        "base_rate": float(base_rate),
        "top_decile_rate": float(top_labels.mean()),
        "lift_at_10pct": float(top_labels.mean() / base_rate) if base_rate else np.nan,
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "average_precision": float(average_precision_score(labels, probabilities)),
    }


def _residual_correction(y, base_prediction, probabilities, fold_ids):
    probability_frame = pd.DataFrame(probabilities)
    corrected = np.zeros(len(y), dtype=float)
    residual = np.asarray(y, dtype=float) - np.asarray(base_prediction, dtype=float)
    for fold in sorted(np.unique(fold_ids)):
        train = fold_ids != fold
        valid = fold_ids == fold
        model = Ridge(alpha=10.0)
        model.fit(probability_frame.loc[train], residual[train])
        corrected[valid] = model.predict(probability_frame.loc[valid])
    final_prediction = base_prediction + corrected
    return {
        "base_rmse": metrics.rmse(y, base_prediction),
        "corrected_rmse": metrics.rmse(y, final_prediction),
        "correction_bias": float(corrected.mean()),
    }


def run(output_dir: Path | None = None) -> dict[str, Path]:
    output_dir = output_dir or config.EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = data.load_train()
    pipeline = FeaturePipeline().fit(raw)
    transformed = pipeline.transform(raw)
    X = transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
    y = transformed[config.INTERNAL_TARGET].astype(float)
    X_numeric, _ = _prepare_model_matrices(X, X.copy())
    thresholds = {"p_q90": float(y.quantile(0.90)), "p_q95": float(y.quantile(0.95))}
    probabilities, fold_ids = _nested_tail_probabilities(X_numeric, y, thresholds)

    lift = pd.DataFrame([
        _lift_table((y.to_numpy() >= threshold).astype(int), probabilities[name], name)
        for name, threshold in thresholds.items()
    ])
    lift.to_csv(output_dir / "tail_probability_lift.csv", index=False)

    ridge_base, base_folds = _ridge_oof(X, y, {}, include_interactions=False)
    ridge_probs, prob_folds = _ridge_oof(X, y, probabilities, include_interactions=False)
    ridge_interactions, interaction_folds = _ridge_oof(X, y, probabilities, include_interactions=True)
    pd.DataFrame([
        {"experiment": "ridge_base", "oof_rmse": metrics.rmse(y, ridge_base), "mean_fold_rmse": base_folds["rmse"].mean()},
        {"experiment": "ridge_tail_probability_features", "oof_rmse": metrics.rmse(y, ridge_probs), "mean_fold_rmse": prob_folds["rmse"].mean()},
        {"experiment": "ridge_tail_probability_plus_interactions", "oof_rmse": metrics.rmse(y, ridge_interactions), "mean_fold_rmse": interaction_folds["rmse"].mean()},
    ]).to_csv(output_dir / "tail_probability_regression_comparison.csv", index=False)

    existing = config.ARTIFACTS_DIR / "oof" / "oof_all_models_20260826_021644.csv"
    if existing.exists():
        oof = pd.read_csv(existing)
        wide = oof.pivot(index="Registration Number", columns="model_name", values="prediction")
        base = (0.5 * wide["catboost"] + 0.45 * wide["ridge"] + 0.05 * wide["elasticnet"]).to_numpy()
        actual = oof.drop_duplicates("Registration Number").set_index("Registration Number").loc[wide.index, "actual"].to_numpy(float)
        correction = _residual_correction(actual, base, probabilities, fold_ids)
        pd.DataFrame([correction]).to_csv(output_dir / "tail_probability_residual_correction.csv", index=False)
        pd.DataFrame({"Registration Number": wide.index, "p_q90": probabilities["p_q90"], "p_q95": probabilities["p_q95"], "base_prediction": base, "residual": actual - base}).to_csv(output_dir / "tail_probability_oof_features.csv", index=False)

    return {
        "lift": output_dir / "tail_probability_lift.csv",
        "regression": output_dir / "tail_probability_regression_comparison.csv",
        "correction": output_dir / "tail_probability_residual_correction.csv",
    }


if __name__ == "__main__":
    for name, path in run().items():
        print(f"{name}: {path}")
