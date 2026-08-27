"""E05D: structural pivot away from CatBoost tuning.

This is the recovery path after E05B failed the promotion rule.
The project does not keep tweaking CatBoost; instead, it tests a different
architecture family on the same feature set and the same frozen blend gate.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"
BASELINE_S05_OOF_RMSE = 20_097_389.205713525
PROMOTION_THRESHOLD = -50_000.0
OUTER_SEEDS = (7, 83, 211)
WEIGHTS = {
    "catboost": 0.302,
    "ridge": 0.102,
    "elasticnet": 0.057,
    "ridge_wr01": 0.539,
}


def load_data() -> Tuple[pd.DataFrame, np.ndarray, Dict[int, Dict[str, np.ndarray]], List[str]]:
    df = pd.read_csv(DATA_DIR / "train_features.csv")
    y = df["annual_turnover"].to_numpy(dtype=float)
    X = df.drop(columns=["annual_turnover", "registration_number"], errors="ignore")
    for col in X.columns:
        if X[col].dtype.kind in "O":
            X[col] = X[col].fillna("<MISSING>").astype(str)
        else:
            med = pd.to_numeric(X[col], errors="coerce").median()
            X[col] = pd.to_numeric(X[col], errors="coerce").fillna(med if pd.notna(med) else 0.0)

    components: Dict[int, Dict[str, np.ndarray]] = {}
    for seed in (7, 83, 211):
        oof = pd.read_csv(ARTIFACTS_DIR / "winner_replication" / f"e04_challenger_oof_{seed}.csv")
        components[seed] = {
            "ridge": oof["ridge_v1"].to_numpy(dtype=float),
            "elasticnet": oof["elasticnet_v1"].to_numpy(dtype=float),
            "wr01": oof["ridge_wr01"].to_numpy(dtype=float),
            "s05": oof["prediction"].to_numpy(dtype=float),
        }

    cat_cols = [c for c in X.columns if X[c].dtype == object or str(X[c].dtype).startswith("string")]
    return X, y, components, cat_cols


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _prepare_numeric_fold(X: pd.DataFrame, tr_idx: np.ndarray, va_idx: np.ndarray) -> Tuple[pd.DataFrame, pd.DataFrame]:
    X_tr = X.iloc[tr_idx].copy()
    X_va = X.iloc[va_idx].copy()
    for col in X.columns:
        if X[col].dtype == object or str(X[col].dtype).startswith("string"):
            mapping = {value: idx for idx, value in enumerate(sorted(X_tr[col].astype(str).dropna().unique().tolist()))}
            X_tr[col] = X_tr[col].astype(str).map(mapping).fillna(-1).astype(float)
            X_va[col] = X_va[col].astype(str).map(mapping).fillna(-1).astype(float)
        else:
            med = pd.to_numeric(X_tr[col], errors="coerce").median()
            fill = 0.0 if pd.isna(med) else float(med)
            X_tr[col] = pd.to_numeric(X_tr[col], errors="coerce").fillna(fill)
            X_va[col] = pd.to_numeric(X_va[col], errors="coerce").fillna(fill)
    return X_tr, X_va


def evaluate_architecture(model_name: str, factory, params: Dict[str, Any], X: pd.DataFrame, y: np.ndarray, outer_seed: int) -> Dict[str, Any]:
    e04_path = ARTIFACTS_DIR / "winner_replication" / f"e04_challenger_oof_{outer_seed}.csv"
    if not e04_path.exists():
        raise FileNotFoundError(f"Missing winner replication OOF for outer seed {outer_seed}: {e04_path}")
    components = pd.read_csv(e04_path)
    fixed = {
        "ridge": components["ridge_v1"].to_numpy(dtype=float),
        "elasticnet": components["elasticnet_v1"].to_numpy(dtype=float),
        "wr01": components["ridge_wr01"].to_numpy(dtype=float),
        "s05": components["prediction"].to_numpy(dtype=float),
    }

    kf = KFold(n_splits=5, shuffle=True, random_state=outer_seed)
    oof = np.zeros_like(y, dtype=float)
    for tr_idx, va_idx in kf.split(X):
        X_tr, X_va = _prepare_numeric_fold(X, tr_idx, va_idx)
        y_tr = y[tr_idx]
        model = factory(**params)
        model.fit(X_tr, y_tr)
        oof[va_idx] = model.predict(X_va)

    replacement = (
        WEIGHTS["catboost"] * oof
        + WEIGHTS["ridge"] * fixed["ridge"]
        + WEIGHTS["elasticnet"] * fixed["elasticnet"]
        + WEIGHTS["ridge_wr01"] * fixed["wr01"]
    )
    s05 = fixed["s05"]
    delta = rmse(y, replacement) - rmse(y, s05)
    return {
        "model_name": model_name,
        "outer_seed": outer_seed,
        "architecture": model_name,
        "candidate_oof_rmse": rmse(y, oof),
        "replacement_rmse": rmse(y, replacement),
        "s05_rmse": rmse(y, s05),
        "paired_delta": float(delta),
        "promote": bool(delta <= PROMOTION_THRESHOLD),
        "params": params,
    }


def main() -> Dict[str, Any]:
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    X, y, components, _ = load_data()

    candidates = [
        (
            "extratrees",
            ExtraTreesRegressor,
            {
                "n_estimators": 1200,
                "max_depth": 16,
                "min_samples_leaf": 1,
                "random_state": 42,
                "n_jobs": -1,
            },
        ),
        (
            "xgboost",
            XGBRegressor,
            {
                "n_estimators": 1500,
                "learning_rate": 0.03,
                "max_depth": 4,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
                "random_state": 42,
                "n_jobs": -1,
            },
        ),
        (
            "lightgbm",
            LGBMRegressor,
            {
                "n_estimators": 1500,
                "learning_rate": 0.03,
                "num_leaves": 31,
                "max_depth": 6,
                "random_state": 42,
                "n_jobs": -1,
                "verbose": -1,
            },
        ),
    ]

    rows: List[Dict[str, Any]] = []
    for model_name, factory, params in candidates:
        for outer_seed in OUTER_SEEDS:
            rows.append(evaluate_architecture(model_name, factory, params, X, y, outer_seed))

    df = pd.DataFrame(rows)
    summary = df.groupby("model_name").agg(
        mean_paired_delta=("paired_delta", "mean"),
        seeds_improved=("promote", "sum"),
        mean_candidate_oof_rmse=("candidate_oof_rmse", "mean"),
        mean_replacement_rmse=("replacement_rmse", "mean"),
    ).reset_index()
    summary["promotion_threshold"] = PROMOTION_THRESHOLD
    summary["promote"] = (summary["mean_paired_delta"] <= PROMOTION_THRESHOLD) & (summary["seeds_improved"] >= 2)
    summary.to_csv(EXPERIMENTS_DIR / "e05d_pivot_summary.csv", index=False)

    decision = {
        "experiment": "E05D Structural Pivot",
        "status": "PROMOTE" if bool((summary["promote"]).any()) else "REJECT",
        "rule": "mean paired improvement vs S05 >= ₹50K and at least 2/3 seeds improve",
        "baseline_s05_oof_rmse": float(BASELINE_S05_OOF_RMSE),
        "promotion_threshold": float(PROMOTION_THRESHOLD),
        "summary": summary.to_dict(orient="records"),
        "full_rows": df.to_dict(orient="records"),
        "recommendation": (
            "Promote the pivot architecture if it clears the gate; otherwise archive the incremental branch and keep the frozen S05/S08 champions."
            if bool((summary["promote"]).any())
            else "Archive the incremental branch after this structural pivot also fails the ₹50K rule; do not continue model tweaking."
        ),
    }
    (EXPERIMENTS_DIR / "e05d_pivot_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


if __name__ == "__main__":
    decision = main()
    print(json.dumps(decision, indent=2))
