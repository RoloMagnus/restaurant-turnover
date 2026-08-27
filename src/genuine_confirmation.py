"""Genuine retrained confirmation for the frozen blend and Q90 challenger."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, ElasticNet
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_squared_error
from sklearn.metrics import average_precision_score, roc_auc_score

from src import config, data, features, models, validation
from src.pipeline import FeaturePipeline
from main import _prepare_catboost_matrices, _prepare_model_matrices


BLEND_WEIGHTS = {"catboost": 0.50, "ridge": 0.45, "elasticnet": 0.05}
SEEDS = (17, 42, 101)


def _ridge_matrix_fit(train_part, valid_part):
    categories = train_part.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [column for column in train_part.columns if column not in categories]
    transformer = ColumnTransformer([
        ("numeric", make_pipeline(StandardScaler()), numeric),
        ("categorical", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categories),
    ])
    return transformer, numeric, categories


def _inner_q90_probability(X_train, y_train, X_valid, threshold, seed):
    inner_splits, _ = validation.get_target_stratified_splits(X_train, y_train, random_state=seed, n_splits=5)
    labels = (y_train.to_numpy() >= threshold).astype(int)
    train_prob = np.zeros(len(X_train), dtype=float)
    hits = np.zeros(len(X_train), dtype=int)
    for inner_train, inner_valid in inner_splits:
        clf = models.get_extratrees_classifier(n_estimators=40, max_depth=10, random_state=seed)
        clf.fit(X_train.iloc[inner_train], labels[inner_train])
        train_prob[inner_valid] = clf.predict_proba(X_train.iloc[inner_valid])[:, 1]
        hits[inner_valid] += 1
    clf = models.get_extratrees_classifier(n_estimators=40, max_depth=10, random_state=seed)
    clf.fit(X_train, labels)
    valid_prob = clf.predict_proba(X_valid)[:, 1]
    return train_prob / np.maximum(hits, 1), valid_prob


def _cat_fit_predict(train_x, train_y, valid_x, valid_y, seed):
    model = models.get_catboost(iterations=100, depth=5, learning_rate=0.05, thread_count=2, random_state=seed)
    cat_features = [i for i, dtype in enumerate(train_x.dtypes) if str(dtype) in {"object", "string", "category"}]
    model.fit(train_x, train_y, cat_features=cat_features, eval_set=(valid_x, valid_y), use_best_model=True, verbose=False)
    return model.predict(valid_x)


def _linear_fit_predict(train_x, train_y, valid_x, kind):
    train_x = train_x.copy()
    valid_x = valid_x.copy()
    for column in train_x.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        train_values = train_x[column].astype("int64").astype(float)
        valid_values = valid_x[column].astype("int64").astype(float)
        train_values[train_values < 0] = np.nan
        valid_values[valid_values < 0] = np.nan
        train_x[column] = train_values
        valid_x[column] = valid_values
    transformer, _, _ = _ridge_matrix_fit(train_x, valid_x)
    model = Ridge(alpha=10.0) if kind == "ridge" else ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=10000)
    pipeline = make_pipeline(transformer, model)
    pipeline.fit(train_x, train_y)
    return pipeline.predict(valid_x)


def _run_protocol(raw, transformed, challenger: bool, seed: int):
    target = config.INTERNAL_TARGET
    X = transformed.drop(columns=[target, config.INTERNAL_ID_COL], errors="ignore")
    y = transformed[target].astype(float)
    threshold = float(y.quantile(0.90))
    X_cat, _ = _prepare_catboost_matrices(X, X.copy())
    X_linear = X.copy()
    outer_splits, _ = validation.get_target_stratified_splits(X, y, random_state=seed)
    fold_rows = []
    predictions = np.zeros(len(y), dtype=float)
    for fold, (train_idx, valid_idx) in enumerate(outer_splits):
        cat_train, cat_valid = X_cat.iloc[train_idx].copy(), X_cat.iloc[valid_idx].copy()
        lin_train, lin_valid = X_linear.iloc[train_idx].copy(), X_linear.iloc[valid_idx].copy()
        y_train, y_valid = y.iloc[train_idx], y.iloc[valid_idx]
        if challenger:
            prepared_train, prepared_valid = _prepare_model_matrices(
                lin_train,
                lin_valid,
            )
            train_prob, valid_prob = _inner_q90_probability(
                prepared_train,
                y_train,
                prepared_valid,
                threshold,
                seed + fold,
            )
            lin_train = lin_train.copy()
            lin_valid = lin_valid.copy()
            lin_train["p_q90"] = train_prob
            lin_valid["p_q90"] = valid_prob
            lin_train["p_q90_sq"] = train_prob ** 2
            lin_valid["p_q90_sq"] = valid_prob ** 2
            cat_train["p_q90"] = train_prob
            cat_valid["p_q90"] = valid_prob
        cat_pred = _cat_fit_predict(cat_train, y_train, cat_valid, y_valid, seed)
        ridge_pred = _linear_fit_predict(lin_train, y_train, lin_valid, "ridge")
        elastic_pred = _linear_fit_predict(lin_train, y_train, lin_valid, "elasticnet")
        blend_pred = (
            BLEND_WEIGHTS["catboost"] * cat_pred
            + BLEND_WEIGHTS["ridge"] * ridge_pred
            + BLEND_WEIGHTS["elasticnet"] * elastic_pred
        )
        predictions[valid_idx] = blend_pred
        fold_rows.append({"seed": seed, "fold": fold, "rmse": float(np.sqrt(mean_squared_error(y_valid, blend_pred)))})
    return predictions, pd.DataFrame(fold_rows)


def run(output_dir: Path | None = None):
    output_dir = output_dir or config.EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    y = transformed[config.INTERNAL_TARGET].astype(float).to_numpy()
    rows, all_predictions = [], {}
    for challenger in (False, True):
        label = "V1_BLEND_Q90_CAL" if challenger else "V1_BLEND"
        for seed in SEEDS:
            start = time.perf_counter()
            prediction, folds = _run_protocol(raw, transformed, challenger, seed)
            elapsed = time.perf_counter() - start
            all_predictions[(label, seed)] = prediction
            rows.append({
                "experiment": label,
                "seed": seed,
                "global_oof_rmse": float(np.sqrt(mean_squared_error(y, prediction))),
                "mean_fold_rmse": folds["rmse"].mean(),
                "fold_rmse_std": folds["rmse"].std(ddof=0),
                "training_time_seconds": elapsed,
            })
            folds.to_csv(output_dir / f"{label}_{seed}_folds.csv", index=False)
    summary = pd.DataFrame(rows)
    summary.to_csv(output_dir / "genuine_q90_confirmation_summary.csv", index=False)
    paired = summary.pivot(index="seed", columns="experiment", values="global_oof_rmse").reset_index()
    paired["delta_rmse_challenger_minus_control"] = paired["V1_BLEND_Q90_CAL"] - paired["V1_BLEND"]
    paired.to_csv(output_dir / "genuine_q90_paired_deltas.csv", index=False)
    pd.DataFrame([{
        "mean_delta": paired["delta_rmse_challenger_minus_control"].mean(),
        "median_delta": paired["delta_rmse_challenger_minus_control"].median(),
        "std_delta": paired["delta_rmse_challenger_minus_control"].std(ddof=0),
        "mean_paired_delta": paired["delta_rmse_challenger_minus_control"].mean(),
        "all_seeds_improved": bool((paired["delta_rmse_challenger_minus_control"] < 0).all()),
        "promotion_threshold": -100_000.0,
        "promote": bool(paired["delta_rmse_challenger_minus_control"].mean() <= -100_000 and (paired["delta_rmse_challenger_minus_control"] < 0).all()),
    }]).to_csv(output_dir / "genuine_q90_promotion_decision.csv", index=False)

    classifier_rows = []
    for seed in SEEDS:
        splits, _ = validation.get_target_stratified_splits(transformed, transformed[config.INTERNAL_TARGET], random_state=seed)
        probabilities = np.zeros(len(y), dtype=float)
        hits = np.zeros(len(y), dtype=int)
        labels = (y >= y.quantile(0.90)).astype(int).to_numpy()
        X_numeric, _ = _prepare_model_matrices(
            transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore"),
            transformed.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore"),
        )
        for train_idx, valid_idx in splits:
            classifier = models.get_extratrees_classifier(n_estimators=50, max_depth=10, random_state=seed)
            classifier.fit(X_numeric.iloc[train_idx], labels[train_idx])
            probabilities[valid_idx] = classifier.predict_proba(X_numeric.iloc[valid_idx])[:, 1]
            hits[valid_idx] = 1
        order = np.argsort(-probabilities)
        top_n = max(1, int(np.ceil(len(labels) * 0.10)))
        classifier_rows.append({
            "seed": seed,
            "q90_roc_auc": roc_auc_score(labels, probabilities),
            "q90_pr_auc": average_precision_score(labels, probabilities),
            "q90_lift_at_10pct": labels[order[:top_n]].mean() / labels.mean(),
        })
    pd.DataFrame(classifier_rows).to_csv(output_dir / "genuine_q90_classifier_metrics_by_seed.csv", index=False)
    return summary


if __name__ == "__main__":
    run()
