"""Post-CV diagnostic reports for benchmark and feature/model decisions."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from src import config


def fold_metric_report(oof: pd.DataFrame) -> pd.DataFrame:
    """Return one RMSE row per real validation fold and model."""
    if "fold" not in oof.columns or (oof["fold"] < 0).all():
        return pd.DataFrame(
            columns=["model", "fold", "n_rows", "fold_rmse", "status"]
        ).assign(status="unavailable_in_frozen_oof")

    rows = []
    for (model, fold), group in oof[oof["fold"] >= 0].groupby(["model_name", "fold"]):
        rows.append(
            {
                "model": model,
                "fold": int(fold),
                "n_rows": int(len(group)),
                "fold_rmse": float(
                    np.sqrt(np.mean((group["actual"] - group["prediction"]) ** 2))
                ),
                "status": "available",
            }
        )
    return pd.DataFrame(rows).sort_values(["model", "fold"]).reset_index(drop=True)


def extreme_error_report(oof: pd.DataFrame) -> pd.DataFrame:
    required = {"Registration Number", "actual", "prediction", "model_name"}
    missing = required.difference(oof.columns)
    if missing:
        raise ValueError(f"OOF data missing columns: {sorted(missing)}")

    rows = []
    for model_name, group in oof.groupby("model_name", sort=True):
        ranked = group.copy()
        ranked["squared_error"] = (ranked["actual"] - ranked["prediction"]) ** 2
        ranked = ranked.sort_values("squared_error", ascending=False)
        total_sse = ranked["squared_error"].sum()
        for top_n in (1, 5, 10, 25, 50):
            n = min(top_n, len(ranked))
            rows.append(
                {
                    "model_name": model_name,
                    "top_n": top_n,
                    "n_used": n,
                    "sse": float(ranked.head(n)["squared_error"].sum()),
                    "sse_share": float(ranked.head(n)["squared_error"].sum() / total_sse)
                    if total_sse else 0.0,
                }
            )
    return pd.DataFrame(rows)


def top_error_rows(oof: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    report = oof.copy()
    report["absolute_error"] = (report["actual"] - report["prediction"]).abs()
    report["squared_error"] = report["absolute_error"] ** 2
    return report.sort_values("squared_error", ascending=False).head(top_n)


def model_comparison_report(oof: pd.DataFrame, training_times: dict[str, float] | None = None) -> pd.DataFrame:
    rows = []
    for model_name, group in oof.groupby("model_name", sort=True):
        actual = group["actual"].to_numpy(float)
        pred = group["prediction"].to_numpy(float)
        residual = actual - pred
        valid_folds = group[group["fold"] >= 0]
        fold_rmse = valid_folds.groupby("fold", dropna=False).apply(
            lambda fold: float(np.sqrt(np.mean((fold["actual"] - fold["prediction"]) ** 2))),
            include_groups=False,
        )
        rows.append(
            {
                "model": model_name,
                "feature_set": "phase10_candidate",
                "target_transform": "raw",
                "global_oof_rmse": float(np.sqrt(np.mean(residual**2))),
                "mean_fold_rmse": float(fold_rmse.mean()) if len(fold_rmse) else np.nan,
                "fold_rmse_std": float(fold_rmse.std(ddof=0)) if len(fold_rmse) else np.nan,
                "mae": float(np.mean(np.abs(residual))),
                "medae": float(np.median(np.abs(residual))),
                "r2": float(1 - np.sum(residual**2) / np.sum((actual - actual.mean()) ** 2)),
                "bias": float(residual.mean()),
                "top_10pct_rmse": float(
                    np.sqrt(np.mean(np.sort(residual**2)[-max(1, int(np.ceil(len(residual) * 0.1))):]))
                ),
                "bottom_90pct_rmse": float(
                    np.sqrt(np.mean(np.sort(residual**2)[:max(1, int(np.floor(len(residual) * 0.9)))]))
                ),
                "max_absolute_error": float(np.max(np.abs(residual))),
                "oof_prediction_std": float(np.std(pred)),
                "training_time": None if training_times is None else training_times.get(model_name),
            }
        )
    return pd.DataFrame(rows).sort_values("global_oof_rmse").reset_index(drop=True)


def residual_correlation_report(oof: pd.DataFrame) -> pd.DataFrame:
    work = oof.copy()
    work["residual"] = work["actual"] - work["prediction"]
    residuals = work.pivot_table(index="Registration Number", columns="model_name", values="residual")
    return residuals.corr()


def residual_correlation_subsets(oof: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Residual correlations for full population, actual-target top 10%, bottom 90%."""
    actual = oof[["Registration Number", "actual"]].drop_duplicates("Registration Number")
    q90 = actual["actual"].quantile(0.90)
    top = set(actual.loc[actual["actual"] >= q90, "Registration Number"])
    bottom = set(actual.loc[actual["actual"] < q90, "Registration Number"])
    return {
        "full": residual_correlation_report(oof),
        "top10pct": residual_correlation_report(
            oof[oof["Registration Number"].isin(top)]
        ),
        "bottom90pct": residual_correlation_report(
            oof[oof["Registration Number"].isin(bottom)]
        ),
    }


def trimmed_rmse_report(oof: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for model_name, group in oof.groupby("model_name", sort=True):
        ranked = group.assign(
            squared_error=(group["actual"] - group["prediction"]) ** 2
        ).sort_values("squared_error", ascending=False)
        for excluded_top_n in (0, 1, 5, 10, 25, 50, 100):
            kept = ranked.iloc[excluded_top_n:]
            rows.append(
                {
                    "model": model_name,
                    "excluded_top_n_errors": excluded_top_n,
                    "n_rows": len(kept),
                    "rmse": float(np.sqrt(kept["squared_error"].mean())),
                }
            )
    return pd.DataFrame(rows)


def tail_classification_report(oof: pd.DataFrame) -> pd.DataFrame:
    thresholds = {
        "Q90": oof["actual"].quantile(0.90),
        "Q95": oof["actual"].quantile(0.95),
        "GE_100M": 100_000_000.0,
    }
    rows = []
    for model_name, group in oof.groupby("model_name", sort=True):
        errors = (group["actual"] - group["prediction"]).abs()
        for label, threshold in thresholds.items():
            mask = group["actual"] >= threshold
            rows.append(
                {
                    "model": model_name,
                    "tail_definition": label,
                    "threshold": float(threshold),
                    "n_tail": int(mask.sum()),
                    "tail_rate": float(mask.mean()),
                    "tail_rmse": float(
                        np.sqrt(np.mean((group.loc[mask, "actual"] - group.loc[mask, "prediction"]) ** 2))
                    ) if mask.any() else np.nan,
                    "tail_mae": float(errors[mask].mean()) if mask.any() else np.nan,
                    "non_tail_rmse": float(
                        np.sqrt(np.mean((group.loc[~mask, "actual"] - group.loc[~mask, "prediction"]) ** 2))
                    ) if (~mask).any() else np.nan,
                }
            )
    return pd.DataFrame(rows)


def nearest_neighbors_for_top_errors(
    oof: pd.DataFrame,
    features: pd.DataFrame,
    top_n: int = 50,
    n_neighbors: int = 5,
) -> pd.DataFrame:
    """Find nearest training rows for each top error using standardized numeric features."""
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler

    ranked_oof = oof.copy()
    ranked_oof["squared_error"] = (ranked_oof["actual"] - ranked_oof["prediction"]) ** 2
    base = ranked_oof.sort_values("squared_error", ascending=False).drop_duplicates("Registration Number").head(top_n)
    ids = base["Registration Number"].tolist()
    numeric = features.select_dtypes(include=["number"]).copy()
    numeric = numeric.replace([np.inf, -np.inf], np.nan).fillna(numeric.median()).fillna(0.0)
    if numeric.shape[1] == 0:
        return pd.DataFrame()
    scaled = StandardScaler().fit_transform(numeric)
    nn = NearestNeighbors(n_neighbors=min(n_neighbors + 1, len(features))).fit(scaled)
    id_to_position = {value: index for index, value in enumerate(features[config.INTERNAL_ID_COL])}
    rows = []
    for _, error_row in base.iterrows():
        position = id_to_position.get(error_row["Registration Number"])
        if position is None:
            continue
        distances, indices = nn.kneighbors(scaled[position].reshape(1, -1))
        for rank, (distance, neighbor_index) in enumerate(zip(distances[0], indices[0])):
            if neighbor_index == position:
                continue
            rows.append(
                {
                    "error_id": error_row["Registration Number"],
                    "error_actual": error_row["actual"],
                    "error_prediction": error_row["prediction"],
                    "error_absolute_error": abs(error_row["actual"] - error_row["prediction"]),
                    "neighbor_rank": rank,
                    "neighbor_id": features.iloc[neighbor_index][config.INTERNAL_ID_COL],
                    "distance": float(distance),
                }
            )
    return pd.DataFrame(rows)


def freeze_benchmark_v1(comparison: pd.DataFrame, output_path: Path | None = None) -> Path:
    output_path = output_path or config.EXPERIMENTS_DIR / "benchmark_v1.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        return output_path
    benchmark = comparison.copy()
    benchmark.insert(0, "benchmark_version", "V1")
    benchmark.insert(1, "frozen_at_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
    benchmark.to_csv(output_path, index=False)
    return output_path


def generate_reports(oof_path: Path, output_dir: Path | None = None) -> dict[str, Path]:
    output_dir = output_dir or config.EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    oof = pd.read_csv(oof_path)
    comparison = model_comparison_report(oof)
    extreme = extreme_error_report(oof)
    errors = top_error_rows(oof)
    trimmed = trimmed_rmse_report(oof)
    tails = tail_classification_report(oof)
    fold_metrics = fold_metric_report(oof)
    residual_corrs = residual_correlation_subsets(oof)
    paths = {
        "comparison": output_dir / "model_diagnostic_report.csv",
        "extreme": output_dir / "extreme_error_contribution.csv",
        "top_errors": output_dir / "top_50_errors.csv",
        "residual_correlation": output_dir / "residual_correlation_matrix.csv",
        "residual_correlation_top10pct": output_dir / "residual_correlation_top10pct.csv",
        "residual_correlation_bottom90pct": output_dir / "residual_correlation_bottom90pct.csv",
        "fold_metrics": output_dir / "fold_metrics.csv",
        "trimmed_rmse": output_dir / "trimmed_rmse_report.csv",
        "tails": output_dir / "tail_classification_report.csv",
        "benchmark": output_dir / "benchmark_v1.csv",
    }
    comparison.to_csv(paths["comparison"], index=False)
    extreme.to_csv(paths["extreme"], index=False)
    errors.to_csv(paths["top_errors"], index=False)
    residual_corrs["full"].to_csv(paths["residual_correlation"])
    residual_corrs["top10pct"].to_csv(paths["residual_correlation_top10pct"])
    residual_corrs["bottom90pct"].to_csv(paths["residual_correlation_bottom90pct"])
    fold_metrics.to_csv(paths["fold_metrics"], index=False)
    trimmed.to_csv(paths["trimmed_rmse"], index=False)
    tails.to_csv(paths["tails"], index=False)
    freeze_benchmark_v1(comparison, paths["benchmark"])
    return paths


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("oof_path", type=Path)
    args = parser.parse_args()
    for name, path in generate_reports(args.oof_path).items():
        print(f"{name}: {path}")
