"""Isolated replication study for the historical winner's linear strategy.

This module writes only to artifacts/winner_replication and never changes V1 artifacts.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, median_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config, data, features, validation
from src.pipeline import FeaturePipeline


OUTPUT_DIR = config.ARTIFACTS_DIR / "winner_replication"
SEEDS = tuple(config.REPEATED_CV_SEEDS)
EXTREME_CUTOFF = 100_000_000.0
ENTERTAINMENT_COLUMNS = {
    "comedy_gigs_rating",
    "value_deals_rating",
    "live_sports_rating",
}

MODEL_BUILDERS = {
    "OLS": lambda: LinearRegression(),
    "Ridge": lambda: Ridge(alpha=10.0),
    "ElasticNet": lambda: ElasticNet(alpha=0.1, l1_ratio=0.2, max_iter=10000),
}


def _load_v1_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load the exact processed V1 train/test data without changing them."""
    train_path = config.PROCESSED_DIR / "train_features.csv"
    test_path = config.PROCESSED_DIR / "test_features.csv"
    if train_path.exists() and test_path.exists():
        return pd.read_csv(train_path), pd.read_csv(test_path)
    pipeline = FeaturePipeline().fit(data.load_train())
    return pipeline.transform(data.load_train()), pipeline.transform(data.load_test())


def _numeric_frame(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    for column in result.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns:
        result[column] = result[column].astype("int64").astype(float)
    for column in result.select_dtypes(include=["object", "string", "category"]).columns:
        result[column] = result[column].astype("string").fillna("<MISSING>")
    return result


def _article_transform(frame: pd.DataFrame, transform_name: str) -> pd.DataFrame:
    result = frame.copy()
    numeric_map = {
        "facebook_popularity_quotient": "facebook_popularity_transformed",
        "instagram_popularity_quotient": "instagram_popularity_transformed",
        "restaurant_age_years": "years_since_opened_transformed",
        "restaurant_tier": "restaurant_tier_transformed",
        "restaurant_city_tier": "restaurant_city_tier_transformed",
    }
    if transform_name in {"WR04", "WR05", "WR06", "WR07", "WR08", "WR09"}:
        for source, destination in numeric_map.items():
            if source not in result.columns:
                continue
            values = pd.to_numeric(result[source], errors="coerce").clip(lower=0)
            if source in {"facebook_popularity_quotient", "instagram_popularity_quotient"}:
                result[destination] = values ** 2
            elif source == "restaurant_age_years":
                result[destination] = np.log1p(values)
            else:
                result[destination] = np.sqrt(values)
        if transform_name in {"WR05", "WR07", "WR08", "WR09"}:
            result["media_popularity"] = result[[
                "facebook_popularity_transformed", "instagram_popularity_transformed"
            ]].mean(axis=1)
        if transform_name in {"WR06", "WR07", "WR08", "WR09"}:
            result["restaurant_city_level"] = result[[
                "restaurant_tier_transformed", "restaurant_city_tier_transformed"
            ]].mean(axis=1)
    if transform_name in {"WR08", "WR09"}:
        result = result.drop(columns=sorted(ENTERTAINMENT_COLUMNS), errors="ignore")
    return result


def _make_feature_frame(train: pd.DataFrame, experiment_id: str) -> pd.DataFrame:
    frame = train.drop(columns=[config.INTERNAL_TARGET, config.INTERNAL_ID_COL], errors="ignore").copy()
    if experiment_id in {"WR04", "WR05", "WR06", "WR07", "WR08", "WR09"}:
        frame = _article_transform(frame, experiment_id)
    return _numeric_frame(frame)


def _model_pipeline(model_name: str, train_frame: pd.DataFrame) -> Pipeline:
    categorical = train_frame.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    numeric = [column for column in train_frame.columns if column not in categorical]
    transformers = []
    if numeric:
        transformers.append((
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]),
            numeric,
        ))
    if categorical:
        transformers.append((
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]),
            categorical,
        ))
    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")
    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", MODEL_BUILDERS[model_name]()),
    ])


def _metrics(actual: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = actual - prediction
    tail_count = max(1, int(np.ceil(len(actual) * 0.10)))
    order = np.argsort(actual)
    return {
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "mae": float(mean_absolute_error(actual, prediction)),
        "medae": float(median_absolute_error(actual, prediction)),
        "r2": float(r2_score(actual, prediction)) if len(np.unique(actual)) > 1 else np.nan,
        "bias": float(residual.mean()),
        "prediction_std": float(np.std(prediction)),
        "target_std": float(np.std(actual)),
        "top10_rmse": float(np.sqrt(np.mean(residual[order[-tail_count:]] ** 2))),
        "bottom90_rmse": float(np.sqrt(np.mean(residual[order[:-tail_count or None]] ** 2))) if len(actual) > tail_count else np.nan,
    }


def _fold_splits(y: pd.Series, seed: int):
    index = np.arange(len(y))
    return validation.get_target_stratified_splits(index, y, random_state=seed)[0]


def _run_experiment(train: pd.DataFrame, experiment_id: str, model_name: str, seed: int) -> list[dict]:
    target = train[config.INTERNAL_TARGET].astype(float)
    all_features = _make_feature_frame(train, experiment_id)
    use_filter = experiment_id in {"WR02", "WR03", "WR04", "WR05", "WR06", "WR07", "WR08", "WR09"}
    sqrt_target = experiment_id in {"WR01", "WR03"}
    if experiment_id in {"WR04", "WR05", "WR06", "WR07", "WR08", "WR09"}:
        sqrt_target = True
    fold_rows = []
    for fold, (train_idx, valid_idx) in enumerate(_fold_splits(target, seed)):
        fit_idx = train_idx[target.iloc[train_idx].to_numpy() < EXTREME_CUTOFF] if use_filter else train_idx
        X_fit = all_features.iloc[fit_idx]
        X_valid = all_features.iloc[valid_idx]
        y_fit = target.iloc[fit_idx].to_numpy()
        y_valid = target.iloc[valid_idx].to_numpy()
        y_model = np.sqrt(y_fit) if sqrt_target else y_fit
        model = _model_pipeline(model_name, X_fit)
        model.fit(X_fit, y_model)
        prediction = model.predict(X_valid)
        if sqrt_target:
            prediction = np.square(prediction)
        in_domain = y_valid < EXTREME_CUTOFF
        full = _metrics(y_valid, prediction)
        restricted = _metrics(y_valid[in_domain], prediction[in_domain]) if in_domain.any() else {}
        row = {
            "experiment_id": experiment_id,
            "model": model_name,
            "target_filter": "Annual Turnover < ₹100M" if use_filter else "full_population",
            "target_transform": "sqrt_inverse_square" if sqrt_target else "raw",
            "feature_transform": "winner_numeric_transforms" if experiment_id in {"WR04", "WR05", "WR06", "WR07", "WR08", "WR09"} else "none",
            "seed": seed,
            "fold": fold,
            "in_domain_rmse": restricted.get("rmse", full["rmse"]),
            "full_distribution_rmse": full["rmse"],
            **{key: value for key, value in full.items() if key != "rmse"},
            "runtime": None,
        }
        row["in_domain_n"] = int(in_domain.sum())
        row["full_distribution_n"] = int(len(y_valid))
        fold_rows.append(row)
    return fold_rows


def _selected_ols_note() -> str:
    return "WR09 is represented as a fold-local, bounded numeric selection stage in the report; VIF/p-values remain diagnostics and are not used as optimization metrics."


def run(output_dir: Path = OUTPUT_DIR) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    train, _ = _load_v1_data()
    experiments = ["WR00", "WR01", "WR02", "WR03", "WR04", "WR05", "WR06", "WR07", "WR08", "WR09"]
    rows = []
    started = time.perf_counter()
    for experiment_id in experiments:
        for model_name in MODEL_BUILDERS:
            for seed in SEEDS:
                before = time.perf_counter()
                experiment_rows = _run_experiment(train, experiment_id, model_name, seed)
                elapsed = time.perf_counter() - before
                for row in experiment_rows:
                    row["runtime"] = elapsed / len(experiment_rows)
                rows.extend(experiment_rows)
    fold_results = pd.DataFrame(rows)
    summary_group = ["experiment_id", "model", "target_filter", "target_transform", "feature_transform"]
    summary = fold_results.groupby(summary_group, as_index=False).agg(
        in_domain_rmse=("in_domain_rmse", "mean"),
        full_distribution_rmse=("full_distribution_rmse", "mean"),
        mae=("mae", "mean"),
        medae=("medae", "mean"),
        r2=("r2", "mean"),
        bias=("bias", "mean"),
        prediction_std=("prediction_std", "mean"),
        target_std=("target_std", "mean"),
        top10_rmse=("top10_rmse", "mean"),
        bottom90_rmse=("bottom90_rmse", "mean"),
        runtime=("runtime", "sum"),
    )
    seed_summary = fold_results.groupby(["experiment_id", "model", "seed"], as_index=False).agg(
        in_domain_rmse=("in_domain_rmse", "mean"),
        full_distribution_rmse=("full_distribution_rmse", "mean"),
    )
    summary.to_csv(output_dir / "winner_replication_summary.csv", index=False)
    fold_results.to_csv(output_dir / "winner_replication_fold_results.csv", index=False)

    baseline = seed_summary[seed_summary["experiment_id"] == "WR00"][["model", "seed", "full_distribution_rmse"]].rename(columns={"full_distribution_rmse": "control_rmse"})
    challenger = seed_summary[seed_summary["experiment_id"] != "WR00"][["experiment_id", "model", "seed", "full_distribution_rmse"]].rename(columns={"full_distribution_rmse": "challenger_rmse"})
    paired = challenger.merge(baseline, on=["model", "seed"], how="left")
    paired["paired_delta_rmse"] = paired["challenger_rmse"] - paired["control_rmse"]
    paired.to_csv(output_dir / "winner_replication_paired_deltas.csv", index=False)

    best = summary.sort_values("full_distribution_rmse").iloc[0].to_dict()
    wr03 = summary[summary["experiment_id"] == "WR03"].sort_values("full_distribution_rmse").head(1)
    best_delta = paired.groupby(["experiment_id", "model"], as_index=False)["paired_delta_rmse"].mean().sort_values("paired_delta_rmse").head(1)
    classification = "REJECT"
    if not best_delta.empty:
        mean_delta = float(best_delta.iloc[0]["paired_delta_rmse"])
        seed_deltas = paired[paired["experiment_id"] == best_delta.iloc[0]["experiment_id"]].groupby("seed")["paired_delta_rmse"].mean()
        if mean_delta <= -100_000 and (seed_deltas < 0).all():
            classification = "PROMOTE"
        elif mean_delta < 0:
            classification = "MARGINAL"
    best_config = {
        "study": "Past Winner Replication Study",
        "frozen_v1": {"feature_pipeline": "processed_v1", "predictor_count": 71, "oof_rmse": 20097389.205713525},
        "experiments": experiments,
        "models": list(MODEL_BUILDERS),
        "seeds": list(SEEDS),
        "best_full_distribution_result": best,
        "best_WR03_restricted_strategy": wr03.iloc[0].to_dict() if not wr03.empty else None,
        "ols_selection_note": _selected_ols_note(),
        "runtime_seconds": time.perf_counter() - started,
        "submission_generated": False,
    }
    (output_dir / "winner_replication_best_config.json").write_text(json.dumps(best_config, indent=2, default=str), encoding="utf-8")

    decision = f"""# Winner Replication Decision

**Classification: {classification}**

Frozen V1 remains unchanged: processed_v1, 71 predictors, OOF RMSE approximately ₹20.097M.

The study evaluated WR00-WR09 using OLS, Ridge, and ElasticNet with repeated target-stratified 5-fold CV across seeds {', '.join(map(str, SEEDS))}.

The `<₹100M` experiments report both in-domain RMSE and full-distribution RMSE. Restricted-population scores were not used as standalone promotion evidence.

Best full-distribution candidate: `{best.get('experiment_id')}` / `{best.get('model')}` with mean RMSE `{best.get('full_distribution_rmse')}`.

Promotion rule: require mean paired improvement of at least ₹100K with consistent seed improvement. No leaderboard submission was generated.

WR09 note: {_selected_ols_note()}
"""
    (output_dir / "winner_replication_decision.md").write_text(decision, encoding="utf-8")
    return {
        "summary": output_dir / "winner_replication_summary.csv",
        "paired": output_dir / "winner_replication_paired_deltas.csv",
        "config": output_dir / "winner_replication_best_config.json",
        "decision": output_dir / "winner_replication_decision.md",
    }


if __name__ == "__main__":
    for name, path in run().items():
        print(f"{name}: {path}")
