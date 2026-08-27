"""E06: cross-fitted residual-learning study against S05.

Rules enforced:
- No CatBoost/XGBoost/LightGBM hyperparameter tuning.
- Use the S05 frozen baseline as the anchor.
- Learn a residual correction using cross-fitted OOF fits only.
- Do not generate a leaderboard submission until the repeated-CV gate clears the ₹50K threshold.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"

BASELINE_S05_OOF_RMSE = 20_097_389.205713525
PROMOTION_THRESHOLD = -50_000.0
OUTER_SEEDS = (7, 83, 211)
REPEATED_SEEDS = (17, 42, 101)


def _prepare_features() -> Tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(DATA_DIR / "train_features.csv")
    y = df["annual_turnover"].to_numpy(dtype=float)
    X = df.drop(columns=["annual_turnover", "registration_number"], errors="ignore").copy()
    for col in X.columns:
        series = pd.to_numeric(X[col], errors="coerce")
        med = series.median()
        fill = 0.0 if pd.isna(med) else float(med)
        X[col] = series.fillna(fill).astype(float)
    return X, y


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _load_s05_reference() -> Dict[int, Dict[str, np.ndarray]]:
    refs: Dict[int, Dict[str, np.ndarray]] = {}
    for seed in OUTER_SEEDS:
        path = ARTIFACTS_DIR / "winner_replication" / f"e04_challenger_oof_{seed}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing S05 OOF file for seed {seed}: {path}")
        oof = pd.read_csv(path)
        refs[seed] = {
            "actual": oof["actual"].to_numpy(dtype=float),
            "s05": oof["prediction"].to_numpy(dtype=float),
        }
    return refs


def _make_residual_targets(y: np.ndarray, s05: np.ndarray) -> np.ndarray:
    return y - s05


def _crossfit_residual(X: pd.DataFrame, y: np.ndarray, s05: np.ndarray, seed: int, model_name: str) -> Dict[str, Any]:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    residual_target = _make_residual_targets(y, s05)
    residual_oof = np.zeros_like(y, dtype=float)

    if model_name == "linear":
        model_factory = lambda: make_pipeline(StandardScaler(), LinearRegression())
    elif model_name == "ridge":
        model_factory = lambda: make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    else:
        raise ValueError(f"Unsupported residual learner: {model_name}")

    for tr_idx, va_idx in kf.split(X):
        X_tr = X.iloc[tr_idx].copy(); X_va = X.iloc[va_idx].copy()
        y_tr = residual_target[tr_idx]
        model = model_factory()
        model.fit(X_tr, y_tr)
        residual_oof[va_idx] = model.predict(X_va)

    corrected = s05 + residual_oof
    delta = _rmse(y, corrected) - _rmse(y, s05)
    return {
        "model_name": model_name,
        "seed": seed,
        "s05_rmse": _rmse(y, s05),
        "corrected_rmse": _rmse(y, corrected),
        "paired_delta": float(delta),
        "improved": bool(delta <= PROMOTION_THRESHOLD),
        "residual_oof_rmse": _rmse(residual_target, residual_oof),
    }


def run() -> Dict[str, Any]:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    X, y = _prepare_features()
    s05_by_seed = _load_s05_reference()
    rows: List[Dict[str, Any]] = []

    candidates = ["linear", "ridge"]
    for model_name in candidates:
        for seed in REPEATED_SEEDS:
            for outer_seed, ref in s05_by_seed.items():
                outer_actual = ref["actual"]
                outer_s05 = ref["s05"]
                row = _crossfit_residual(X, outer_actual, outer_s05, seed, model_name)
                rows.append({
                    "model_name": model_name,
                    "outer_seed": outer_seed,
                    "cv_seed": seed,
                    "s05_rmse": row["s05_rmse"],
                    "corrected_rmse": row["corrected_rmse"],
                    "paired_delta": row["paired_delta"],
                    "improved": row["improved"],
                })

    df = pd.DataFrame(rows)
    summary = (
        df.groupby("model_name")
        .agg(
            mean_paired_delta=("paired_delta", "mean"),
            improved_seeds=("improved", "sum"),
            total_checks=("paired_delta", "size"),
            mean_s05_rmse=("s05_rmse", "mean"),
            mean_corrected_rmse=("corrected_rmse", "mean"),
        )
        .reset_index()
    )
    summary["promotion_threshold"] = PROMOTION_THRESHOLD
    summary["promote"] = (summary["mean_paired_delta"] <= PROMOTION_THRESHOLD) & (summary["improved_seeds"] >= 2)

    decision = {
        "experiment": "E06 Cross-fitted residual learning against S05",
        "status": "PROMOTE" if bool(summary["promote"].any()) else "REJECT",
        "rule": "mean paired improvement vs S05 >= ₹50K and at least 2/3 seeds improve",
        "baseline_s05_oof_rmse": float(BASELINE_S05_OOF_RMSE),
        "promotion_threshold": float(PROMOTION_THRESHOLD),
        "summary": summary.to_dict(orient="records"),
        "full_rows": df.to_dict(orient="records"),
        "guardrails": {
            "no_catboost_tuning": True,
            "no_xgboost_tuning": True,
            "no_lightgbm_tuning": True,
            "no_leaderboard_submission": True,
        },
        "recommendation": (
            "Promote E06 if it clears the gate; otherwise keep S05 and S08 frozen and archive the residual-learning branch."
            if bool(summary["promote"].any())
            else "No submission allowed; keep S05 and S08 frozen and stop the incremental branch unless E06 clears the repeated-CV gate."
        ),
    }

    (EXPERIMENTS_DIR / "e06_cross_fitted_residual_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


if __name__ == "__main__":
    decision = run()
    print(json.dumps(decision, indent=2))
