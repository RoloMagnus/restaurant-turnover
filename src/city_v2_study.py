"""Controlled CITY00-CITY06 representation study."""
from __future__ import annotations

from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from src import cleaning, config, data, models, tuning, validation
from src.pipeline import FeaturePipeline
from main import _prepare_catboost_matrices, _prepare_model_matrices


CITY_COLUMNS = {
    "city_raw",
    "city_normalized",
    "city_canonical",
    "primary_city",
    "state",
    "city_component_count",
    "city_is_compound",
    "city_is_alias",
    "city_is_region",
    "city_frequency",
    "city_is_rare_le_1",
    "city_is_rare_le_2",
    "city_is_rare_le_5",
    "city_is_rare",
    "city_raw_encoded",
    "city_clean_encoded",
    "primary_city_encoded",
    "state_encoded",
}


def _base_data():
    raw = data.load_train()
    transformed = FeaturePipeline().fit_transform(raw)
    city_normalized = cleaning.normalize_city_values(raw[config.RAW_CITY_COLUMN], aliases={})
    city_canonical = cleaning.normalize_city_values(raw[config.RAW_CITY_COLUMN])
    transformed = transformed.copy()
    transformed["city_normalized"] = city_normalized.to_numpy()
    transformed["city_canonical"] = city_canonical.to_numpy()
    transformed["city_is_verified_alias"] = city_normalized.ne(city_canonical).astype("int8").to_numpy()
    transformed["city_hierarchy"] = (
        transformed["state"].astype("string").fillna("unknown")
        + "|"
        + transformed["primary_city"].astype("string").fillna("unknown")
    )
    return raw, transformed


def _variant(transformed: pd.DataFrame, name: str) -> pd.DataFrame:
    target = {config.INTERNAL_TARGET, config.INTERNAL_ID_COL}
    noncity = [column for column in transformed.columns if column not in CITY_COLUMNS]
    if name == "CITY00":
        keep_city = sorted(CITY_COLUMNS.intersection(transformed.columns))
    elif name == "CITY01":
        keep_city = [column for column in ["city_normalized"] if column in transformed]
    elif name == "CITY02":
        keep_city = [column for column in ["city_normalized", "city_canonical", "city_is_verified_alias"] if column in transformed]
    elif name == "CITY03":
        keep_city = [column for column in ["city_normalized", "city_canonical", "city_is_verified_alias", "primary_city", "state", "city_hierarchy"] if column in transformed]
    elif name == "CITY04":
        keep_city = [column for column in ["city_normalized", "city_canonical", "city_is_verified_alias", "primary_city", "state", "city_hierarchy", "city_component_count", "city_is_compound", "city_is_alias", "city_is_region"] if column in transformed]
    elif name == "CITY05":
        keep_city = [column for column in ["city_normalized", "city_canonical", "city_is_verified_alias", "city_frequency", "city_is_rare_le_1", "city_is_rare_le_2", "city_is_rare_le_5", "city_is_rare"] if column in transformed]
    elif name == "CITY06":
        keep_city = sorted(CITY_COLUMNS.union({"city_normalized", "city_canonical", "city_is_verified_alias", "city_hierarchy"}).intersection(transformed.columns))
    else:
        raise ValueError(f"Unknown city variant: {name}")
    return transformed[list(dict.fromkeys(noncity + keep_city + list(target)))].copy()


def _q90_auc(X, y, seed):
    labels = (y.to_numpy() >= y.quantile(0.90)).astype(int)
    splits, _ = validation.get_target_stratified_splits(X, y, random_state=seed)
    probabilities = np.zeros(len(y), dtype=float)
    for train_idx, valid_idx in splits:
        classifier = models.get_extratrees_classifier(n_estimators=50, max_depth=10, random_state=seed)
        classifier.fit(X.iloc[train_idx], labels[train_idx])
        probabilities[valid_idx] = classifier.predict_proba(X.iloc[valid_idx])[:, 1]
    order = np.argsort(-probabilities)
    top_n = max(1, int(np.ceil(len(labels) * 0.10)))
    return {
        "q90_roc_auc": float(roc_auc_score(labels, probabilities)),
        "q90_pr_auc": float(average_precision_score(labels, probabilities)),
        "q90_lift_at_10pct": float(labels[order[:top_n]].mean() / labels.mean()),
    }


def run(output_dir: Path | None = None, confirmation: bool = True):
    output_dir = output_dir or config.EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    raw, transformed = _base_data()
    y = transformed[config.INTERNAL_TARGET].astype(float)
    seeds = tuple(config.REPEATED_CV_SEEDS) if confirmation else (config.RANDOM_STATE,)
    rows = []
    auc_rows = []

    for variant_name in ["CITY00", "CITY01", "CITY02", "CITY03", "CITY04", "CITY05", "CITY06"]:
        frame = _variant(transformed, variant_name)
        X = frame.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore")
        numeric, _ = _prepare_model_matrices(X, X.copy())
        categorical, _ = _prepare_catboost_matrices(X, X.copy())
        auc = _q90_auc(numeric, y, config.RANDOM_STATE)
        auc_rows.append({"feature_set": variant_name, **auc})
        for model_name, factory, matrix, params in [
            ("ridge", models.get_ridge, numeric, {"alpha": 10.0}),
            ("catboost_native", models.get_catboost, categorical, {"iterations": 10, "depth": 4, "learning_rate": 0.05, "thread_count": 2}),
        ]:
            start = time.perf_counter()
            result = tuning.run_repeated_cv(
                factory,
                params,
                matrix,
                y,
                mode="confirm" if confirmation else "dev",
                seeds=seeds,
                target_transform="raw",
            )
            elapsed = time.perf_counter() - start
            rows.append({
                "feature_set": variant_name,
                "model": model_name,
                "n_features": matrix.shape[1],
                "global_oof_rmse": result["diagnostics"]["oof_rmse"],
                "mean_fold_rmse": result["diagnostics"].get("fold_rmse_mean"),
                "fold_rmse_std": result["diagnostics"].get("fold_rmse_std"),
                "training_time_seconds": elapsed,
                "seeds": ",".join(map(str, seeds)),
            })
    report = pd.DataFrame(rows)
    baseline = report[report["feature_set"] == "CITY00"].set_index("model")["global_oof_rmse"].to_dict()
    report["delta_vs_CITY00"] = report.apply(lambda row: row["global_oof_rmse"] - baseline[row["model"]], axis=1)
    report.to_csv(output_dir / "city_v2_model_comparison.csv", index=False)
    auc_report = pd.DataFrame(auc_rows)
    auc_baseline = auc_report.loc[auc_report["feature_set"] == "CITY00", "q90_roc_auc"].iloc[0]
    auc_report["delta_q90_auc_vs_CITY00"] = auc_report["q90_roc_auc"] - auc_baseline
    auc_report.to_csv(output_dir / "city_v2_q90_auc_comparison.csv", index=False)
    return report, auc_report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--confirmation", action="store_true")
    args = parser.parse_args()
    report, auc_report = run(confirmation=args.confirmation)
    print(report.to_string(index=False))
    print(auc_report.to_string(index=False))
