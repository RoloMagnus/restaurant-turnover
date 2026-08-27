"""Revised classifier-first tail study (P1-P10)."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src import config, data, diagnostics, ensemble, features, models, tuning
from src.pipeline import FeaturePipeline
from main import _prepare_catboost_matrices, _prepare_model_matrices


TAIL_THRESHOLDS = {
    "Q90": lambda y: float(np.quantile(y, 0.90)),
    "Q95": lambda y: float(np.quantile(y, 0.95)),
    "GE_100M": lambda y: 100_000_000.0,
}


def _load_data():
    raw = data.load_train()
    pipeline = FeaturePipeline().fit(raw)
    transformed = pipeline.transform(raw)
    target = config.INTERNAL_TARGET
    X = transformed.drop(columns=[target, config.INTERNAL_ID_COL], errors="ignore")
    y = transformed[target].astype(float)
    return raw, transformed, X, y


def _classification_cv(factory, params, X, labels, y_reg, seeds, native_catboost=False):
    repeated = tuning.validation.get_repeated_target_stratified_splits(
        X=X, y=y_reg, seeds=seeds, n_splits=config.N_FOLDS, q=config.TARGET_STRAT_BINS
    )
    probabilities = np.zeros(len(labels), dtype=float)
    hits = np.zeros(len(labels), dtype=int)
    fold_rows = []
    for repeat in repeated:
        for fold, (train_idx, valid_idx) in enumerate(repeat["splits"]):
            model = factory(**params)
            if native_catboost:
                cat_features = [
                    i for i, dtype in enumerate(X.dtypes)
                    if str(dtype) in {"object", "string", "category"}
                ]
                model.fit(
                    X.iloc[train_idx], labels.iloc[train_idx],
                    cat_features=cat_features, verbose=False,
                )
            else:
                model.fit(X.iloc[train_idx], labels.iloc[train_idx])
            probabilities[valid_idx] += model.predict_proba(X.iloc[valid_idx])[:, 1]
            hits[valid_idx] += 1
            fold_prob = probabilities[valid_idx] / np.maximum(hits[valid_idx], 1)
            fold_rows.append({
                "seed": repeat["seed"], "fold": fold,
                "roc_auc": roc_auc_score(labels.iloc[valid_idx], fold_prob),
                "average_precision": average_precision_score(labels.iloc[valid_idx], fold_prob),
                "n_valid": len(valid_idx),
            })
    probabilities /= np.maximum(hits, 1)
    return probabilities, pd.DataFrame(fold_rows)


def _classification_metrics(labels, probabilities):
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    predicted = (probabilities >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)) if labels.any() and (~labels.astype(bool)).any() else np.nan,
        "average_precision": float(average_precision_score(labels, probabilities)),
        "brier": float(brier_score_loss(labels, probabilities)),
        "precision_at_50": float(labels[predicted == 1].mean()) if predicted.any() else 0.0,
        "recall_at_50": float(predicted[labels == 1].mean()) if labels.any() else 0.0,
        "positive_rate": float(labels.mean()),
    }


def _consensus_extreme_table(oof):
    work = oof.copy()
    work["absolute_error"] = (work["actual"] - work["prediction"]).abs()
    work["error_rank"] = work.groupby("model_name")["absolute_error"].rank(method="average", ascending=False)
    return (
        work.groupby("Registration Number", as_index=False)
        .agg(
            actual=("actual", "first"),
            model_count=("model_name", "nunique"),
            mean_absolute_error=("absolute_error", "mean"),
            max_absolute_error=("absolute_error", "max"),
            mean_error_rank=("error_rank", "mean"),
            models_in_top50=("error_rank", lambda values: int((values <= 50).sum())),
        )
        .sort_values(["models_in_top50", "mean_error_rank", "max_absolute_error"], ascending=[False, True, False])
    )


def _tail_soft_mixture(y, cat_pred, linear_pred, tail_probability):
    candidates = []
    for strength in np.linspace(0.0, 1.0, 21):
        weight = np.clip(strength * tail_probability, 0.0, 1.0)
        prediction = weight * cat_pred + (1.0 - weight) * linear_pred
        candidates.append({
            "strength": strength,
            "rmse": float(np.sqrt(np.mean((y - prediction) ** 2))),
            "mean_tail_weight": float(weight.mean()),
        })
    return pd.DataFrame(candidates).sort_values("rmse").iloc[0].to_dict()


def run(
    output_dir: Path | None = None,
    confirmation: bool = False,
    with_catboost: bool = False,
    with_specialists: bool = False,
) -> dict[str, Path]:
    output_dir = output_dir or config.EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    raw, transformed, X, y = _load_data()
    y_values = y.to_numpy()
    seeds = tuple(config.REPEATED_CV_SEEDS) if confirmation else (config.RANDOM_STATE,)

    X_numeric, _ = _prepare_model_matrices(X, X.copy())
    X_cat, _ = _prepare_catboost_matrices(X, X.copy())
    classifier_rows = []
    classifier_predictions = {}

    # P1: true tail classification, evaluated with regression-stratified OOF folds.
    for tail_name, threshold_fn in TAIL_THRESHOLDS.items():
        threshold = threshold_fn(y_values)
        labels = pd.Series((y_values >= threshold).astype(int))
        classifier_candidates = [
            ("extratrees_classifier", models.get_extratrees_classifier, {"n_estimators": 50, "max_depth": 10}, X_numeric, False),
        ]
        if tail_name == "Q90" and with_catboost:
            classifier_candidates.append(
                ("catboost_classifier_native", models.get_catboost_classifier, {"iterations": 25, "depth": 4, "thread_count": 2}, X_cat, True)
            )
        for model_name, factory, params, matrix, native in classifier_candidates:
            start = time.perf_counter()
            probabilities, folds = _classification_cv(factory, params, matrix, labels, y, seeds, native)
            elapsed = time.perf_counter() - start
            row = {
                "tail_definition": tail_name,
                "threshold": threshold,
                "model": model_name,
                "training_time_seconds": elapsed,
                "fold_roc_auc_mean": folds["roc_auc"].mean(),
                "fold_roc_auc_std": folds["roc_auc"].std(ddof=0),
                **_classification_metrics(labels, probabilities),
            }
            classifier_rows.append(row)
            classifier_predictions[f"{tail_name}_{model_name}"] = probabilities
    pd.DataFrame(classifier_rows).to_csv(output_dir / "focused_tail_classifier_report.csv", index=False)

    # P2/P4/P8/P10 normal-regime diagnostics use the existing OOF regressors.
    oof_path = config.ARTIFACTS_DIR / "oof" / "oof_all_models_20260826_021644.csv"
    if oof_path.exists():
        existing_oof = pd.read_csv(oof_path)
        consensus = _consensus_extreme_table(existing_oof)
        consensus.head(50).to_csv(output_dir / "focused_consensus_top50_errors.csv", index=False)
        consensus.head(6).to_csv(output_dir / "focused_six_catastrophic_restaurants.csv", index=False)
        diagnostics.residual_correlation_report(existing_oof).to_csv(output_dir / "focused_consensus_residual_correlation.csv")
        neighbor_numeric = transformed.select_dtypes(include=["number"]).columns.tolist()
        neighbor_columns = list(dict.fromkeys([config.INTERNAL_ID_COL] + neighbor_numeric))
        diagnostics.nearest_neighbors_for_top_errors(
            existing_oof[existing_oof["model_name"] == "elasticnet"],
            transformed[neighbor_columns],
            top_n=6,
        ).to_csv(output_dir / "focused_six_catastrophic_neighbors.csv", index=False)

    # P3/P8: deterministic requested interactions, measured with tail AUC deltas.
    enriched = features.add_tail_interaction_features(X)
    interaction_report = []
    for interaction in features.TAIL_INTERACTION_DEFINITIONS:
        cols = [column for column in enriched.columns if column.startswith("tail_interaction_") and column.endswith(interaction)]
        candidate = pd.concat([X, enriched[cols]], axis=1) if cols else X
        numeric_candidate, _ = _prepare_model_matrices(candidate, candidate.copy())
        threshold = TAIL_THRESHOLDS["Q90"](y_values)
        labels = pd.Series((y_values >= threshold).astype(int))
        probabilities, _ = _classification_cv(
            models.get_extratrees_classifier,
            {"n_estimators": 50, "max_depth": 8},
            numeric_candidate, labels, y, (config.RANDOM_STATE,), False,
        )
        interaction_report.append({
            "interaction": interaction,
            "tail_definition": "Q90",
            "roc_auc": roc_auc_score(labels, probabilities),
            "average_precision": average_precision_score(labels, probabilities),
        })
    pd.DataFrame(interaction_report).to_csv(output_dir / "focused_tail_interaction_ablation.csv", index=False)

    # P5/P6: optional specialist regressors. Keep these opt-in so diagnostics finish first.
    if with_specialists:
        tail_mask = y_values >= TAIL_THRESHOLDS["Q90"](y_values)
        specialist_rows = []
        specialist_candidates = [
            ("extratrees_tail_specialist", models.get_extratrees, {"n_estimators": 50, "max_depth": 10, "min_samples_leaf": 2}, X_numeric),
        ]
        if with_catboost:
            specialist_candidates.append(
                ("catboost_fast_native", models.get_catboost, {"iterations": 25, "depth": 4, "learning_rate": 0.05, "thread_count": 2}, X_cat)
            )
        for name, factory, params, matrix in specialist_candidates:
            result = tuning.run_repeated_cv(factory, params, matrix, y, mode="confirm" if confirmation else "dev", target_transform="raw")
            specialist_rows.append({"model": name, "regression_oof_rmse": result["diagnostics"]["oof_rmse"], "tail_rmse": float(np.sqrt(np.mean((y_values[tail_mask] - result["oof_prediction"][tail_mask]) ** 2)))})
        pd.DataFrame(specialist_rows).to_csv(output_dir / "focused_tail_specialists.csv", index=False)

    # P7: use soft mixture only when the Q90 classifier has usable signal.
    classifier_report = pd.DataFrame(classifier_rows)
    q90_key = "Q90_catboost_classifier_native" if "Q90_catboost_classifier_native" in classifier_predictions else "Q90_extratrees_classifier"
    q90_cat = classifier_predictions[q90_key]
    classifier_auc = float(roc_auc_score((y_values >= TAIL_THRESHOLDS["Q90"](y_values)).astype(int), q90_cat))
    mixture_path = output_dir / "focused_tail_soft_mixture.csv"
    if classifier_auc > 0.60 and oof_path.exists():
        existing = pd.read_csv(oof_path)
        cat_pred = existing.loc[existing["model_name"] == "catboost", "prediction"].to_numpy()
        linear_pred = existing.loc[existing["model_name"] == "elasticnet", "prediction"].to_numpy()
        mixture = _tail_soft_mixture(y_values, cat_pred, linear_pred, q90_cat)
        pd.DataFrame([{"classifier_auc": classifier_auc, "enabled": True, **mixture}]).to_csv(mixture_path, index=False)
    else:
        pd.DataFrame([{"classifier_auc": classifier_auc, "enabled": False, "reason": "classifier_signal_below_0.60"}]).to_csv(mixture_path, index=False)

    # P9 explicit confirmation summary; P10 normal-regime ensemble remains diagnostic-only.
    pd.DataFrame([{"mode": "confirm" if confirmation else "dev", "folds": config.N_FOLDS, "seeds": ",".join(map(str, seeds)), "classifier_auc_q90": classifier_auc}]).to_csv(output_dir / "focused_confirmation_summary.csv", index=False)
    if oof_path.exists():
        existing = pd.read_csv(oof_path)
        normal = existing[existing["actual"] < TAIL_THRESHOLDS["Q90"](y_values)]
        normal_wide = normal.pivot(index="Registration Number", columns="model_name", values="prediction").dropna()
        actual = normal.drop_duplicates("Registration Number").set_index("Registration Number").loc[normal_wide.index, "actual"]
        normal_results = ensemble.search_weighted_ensemble(actual.to_numpy(), {col: normal_wide[col].to_numpy() for col in normal_wide.columns if col in {"ridge", "elasticnet", "catboost"}}, step=0.05)
        pd.DataFrame([{"normal_regime_oof_rmse": normal_results["rmse"], **normal_results["weights"]}]).to_csv(output_dir / "focused_normal_regime_ensemble.csv", index=False)

    return {
        "classifier": output_dir / "focused_tail_classifier_report.csv",
        "consensus": output_dir / "focused_consensus_top50_errors.csv",
        "neighbors": output_dir / "focused_six_catastrophic_neighbors.csv",
        "interactions": output_dir / "focused_tail_interaction_ablation.csv",
        "mixture": mixture_path,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation", action="store_true")
    parser.add_argument("--with-catboost", action="store_true")
    parser.add_argument("--with-specialists", action="store_true")
    args = parser.parse_args()
    for name, path in run(
        confirmation=args.confirmation,
        with_catboost=args.with_catboost,
        with_specialists=args.with_specialists,
    ).items():
        print(f"{name}: {path}")
