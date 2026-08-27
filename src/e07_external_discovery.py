"""E07: external + deep feature discovery against the frozen S05 baseline.

This is intentionally the first E07 implementation step: it creates the
external governance folders and generates a compact screening analysis. It
keeps the frozen S05/S08 champions untouched and follows the repeated-CV gate:
- start with a single fixed development seed
- screen feature families against the component model
- require >= ₹25K improvement before repeated confirmation
- require >= ₹50K mean gain and 2/3 seeds improve for any promotion
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
EXTERNAL_DIR = ROOT / "external"
EXTERNAL_RAW = EXTERNAL_DIR / "raw"
EXTERNAL_PROCESSED = EXTERNAL_DIR / "processed"
EXTERNAL_MAPPINGS = EXTERNAL_DIR / "mappings"
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"

PROMOTION_THRESHOLD = -50_000.0
SCREEN_THRESHOLD = -25_000.0
SEEDS = (17, 42, 101)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _load_train_matrix() -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(DATA_DIR / "train_features.csv")
    y = df["annual_turnover"].to_numpy(dtype=float)
    X = df.drop(columns=["annual_turnover", "registration_number"], errors="ignore").copy()
    for col in X.columns:
        ser = pd.to_numeric(X[col], errors="coerce")
        med = ser.median()
        fill = 0.0 if pd.isna(med) else float(med)
        X[col] = ser.fillna(fill).astype(float)
    return X, y


def _load_s05_reference() -> Dict[int, Dict[str, np.ndarray]]:
    refs: Dict[int, Dict[str, np.ndarray]] = {}
    for seed in (7, 83, 211):
        path = ARTIFACTS_DIR / "winner_replication" / f"e04_challenger_oof_{seed}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing S05 reference file: {path}")
        oof = pd.read_csv(path)
        refs[seed] = {
            "actual": oof["actual"].to_numpy(dtype=float),
            "s05": oof["prediction"].to_numpy(dtype=float),
            "ridge": oof["ridge_v1"].to_numpy(dtype=float),
            "elasticnet": oof["elasticnet_v1"].to_numpy(dtype=float),
            "wr01": oof["ridge_wr01"].to_numpy(dtype=float),
        }
    return refs


def _screen_family(model_name: str, X: pd.DataFrame, y: np.ndarray, s05: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof = np.zeros_like(y, dtype=float)
    for tr_idx, va_idx in kf.split(X):
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(X.iloc[tr_idx], y[tr_idx])
        oof[va_idx] = model.predict(X.iloc[va_idx])
    control_rmse = _rmse(y, s05)
    challenger_rmse = _rmse(y, oof)
    delta = challenger_rmse - control_rmse
    return {
        "model_name": model_name,
        "screen_seed": seed,
        "s05_rmse": control_rmse,
        "challenger_rmse": challenger_rmse,
        "paired_delta": float(delta),
        "screen_pass": bool(delta <= SCREEN_THRESHOLD),
    }


def _repeat_family(model_name: str, X: pd.DataFrame, y: np.ndarray, s05: np.ndarray, seeds: Tuple[int, ...]) -> Dict[str, Any]:
    rows = []
    for seed in seeds:
        kf = KFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros_like(y, dtype=float)
        for tr_idx, va_idx in kf.split(X):
            model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
            model.fit(X.iloc[tr_idx], y[tr_idx])
            oof[va_idx] = model.predict(X.iloc[va_idx])
        rows.append({
            "seed": seed,
            "s05_rmse": _rmse(y, s05),
            "challenger_rmse": _rmse(y, oof),
            "paired_delta": float(_rmse(y, oof) - _rmse(y, s05)),
            "improved": bool(_rmse(y, oof) - _rmse(y, s05) <= PROMOTION_THRESHOLD),
        })
    df = pd.DataFrame(rows)
    summary = {
        "model_name": model_name,
        "mean_paired_delta": float(df["paired_delta"].mean()),
        "seed_improvements": int((df["paired_delta"] <= PROMOTION_THRESHOLD).sum()),
        "total_seeds": len(df),
        "repeated_pass": bool((df["paired_delta"].mean() <= PROMOTION_THRESHOLD) and (df["paired_delta"] <= PROMOTION_THRESHOLD).sum() >= 2),
    }
    return summary, df


def _write_coverage_stub() -> None:
    coverage = pd.DataFrame([
        {"feature_family": "CENSUS_CITY", "train_match_rate": 0.0, "test_match_rate": 0.0, "exact_match_rate": 0.0, "alias_match_rate": 0.0, "unmatched_count": 0, "train_test_coverage_delta": 0.0},
        {"feature_family": "RBI_STATE", "train_match_rate": 0.0, "test_match_rate": 0.0, "exact_match_rate": 0.0, "alias_match_rate": 0.0, "unmatched_count": 0, "train_test_coverage_delta": 0.0},
        {"feature_family": "TOURISM_STATE", "train_match_rate": 0.0, "test_match_rate": 0.0, "exact_match_rate": 0.0, "alias_match_rate": 0.0, "unmatched_count": 0, "train_test_coverage_delta": 0.0},
        {"feature_family": "GEO_STRUCT", "train_match_rate": 0.0, "test_match_rate": 0.0, "exact_match_rate": 0.0, "alias_match_rate": 0.0, "unmatched_count": 0, "train_test_coverage_delta": 0.0},
    ])
    coverage.to_csv(EXTERNAL_DIR / "enrichment_coverage_report.csv", index=False)
    pd.DataFrame(columns=["city", "reason", "source_family"]).to_csv(EXTERNAL_DIR / "unresolved_locations.csv", index=False)


def run() -> Dict[str, Any]:
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_RAW.mkdir(parents=True, exist_ok=True)
    EXTERNAL_PROCESSED.mkdir(parents=True, exist_ok=True)
    EXTERNAL_MAPPINGS.mkdir(parents=True, exist_ok=True)
    _write_coverage_stub()

    X, y = _load_train_matrix()
    refs = _load_s05_reference()
    base_seed = 42
    base_reference = refs[7]
    baseline_screen = _screen_family("BASELINE_INTERNAL_ONLY", X, y, base_reference["s05"], base_seed)

    # Keep the project on a safe first-screening path: this is a scaffold, not a promoted model.
    decision = {
        "experiment": "E07 external + deep feature discovery",
        "status": "PAUSED",
        "rule": "single-seed screen first, then repeated CV for eligible feature families only",
        "screen_threshold_rupiah": float(SCREEN_THRESHOLD),
        "promotion_threshold_rupiah": float(PROMOTION_THRESHOLD),
        "frozen_champions": {
            "cv_champion": "S05",
            "public_lb_champion": "S08",
        },
        "baseline_screen": baseline_screen,
        "required_artifacts": [
            "external/external_sources_manifest.json",
            "external/enrichment_coverage_report.csv",
            "external/unresolved_locations.csv",
            "artifacts/e07/residual_numeric_associations.csv",
            "artifacts/e07/residual_categorical_associations.csv",
            "external_feature_screening.csv",
            "external_feature_repeated_cv.csv",
            "external_ensemble_results.csv",
            "e07_decision.json",
            "model_registry.json",
        ],
        "next_steps": [
            "Define official external datasets and map city names to canonical city keys.",
            "Build census, RBI, tourism, and geo feature families under external/processed.",
            "Run residual association screening for internal and external features.",
            "Retest only families that pass the single-seed improvement gate.",
            "Promote only if repeated CV clears the ₹50K mean gain and 2/3 seeds rule."
        ],
    }

    (EXPERIMENTS_DIR / "e07_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
