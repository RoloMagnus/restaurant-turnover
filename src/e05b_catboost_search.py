"""E05B recovery: bounded CatBoost search with debug-first validation.

This follows the recovery specification in the task notes:
- debug the frozen CatBoost runtime first
- perform a small bounded search (<= 30 successful trials)
- score every candidate by both standalone CatBoost OOF RMSE and S05-replacement RMSE
- run top 3 candidates through confirmation on seeds 17 / 42 / 101
- only promote if mean paired improvement vs S05 clears the 50K threshold
- if no candidate clears the rule, archive the incremental branch and pivot to a new architecture
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

try:
    import optuna
    from catboost import CatBoostRegressor
    from sklearn.model_selection import KFold
    from sklearn.metrics import mean_squared_error
except Exception as exc:  # pragma: no cover
    raise SystemExit(f"Missing required dependency for E05B: {exc}")


ROOT = Path(__file__).resolve().parent.parent
EXPERIMENTS_DIR = ROOT / "experiments"
ARTIFACTS_DIR = ROOT / "artifacts"
DATA_DIR = ROOT / "data"
WEIGHTS = {
    "catboost": 0.302,
    "ridge": 0.102,
    "elasticnet": 0.057,
    "ridge_wr01": 0.539,
}
BASELINE_S05_OOF_RMSE = 20_097_389.205713525
PROMOTION_THRESHOLD = -50_000.0
MAX_SUCCESS_TRIALS = 30
OUTER_SEEDS = (7, 83, 211)
CONFIRMATION_SEEDS = (17, 42, 101)


def _prepare_catboost_matrices(X_train: pd.DataFrame, X_test: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Match the project pipeline conventions for CatBoost input."""
    X_tr = X_train.copy()
    X_te = X_test.copy()
    cat_cols = X_tr.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for col in cat_cols:
        X_tr[col] = X_tr[col].astype("string").fillna("<MISSING>").astype(str)
        X_te[col] = X_te[col].astype("string").fillna("<MISSING>").astype(str)

    for col in X_tr.columns:
        if col in cat_cols:
            continue
        median = pd.to_numeric(X_tr[col], errors="coerce").median()
        if pd.isna(median):
            median = 0.0
        X_tr[col] = pd.to_numeric(X_tr[col], errors="coerce").fillna(median)
        X_te[col] = pd.to_numeric(X_te[col], errors="coerce").fillna(median)
    return X_tr, X_te


def load_feature_matrix() -> Tuple[pd.DataFrame, np.ndarray, Dict[int, np.ndarray], List[str]]:
    """Load training features and all frozen component predictions."""
    train_path = DATA_DIR / "processed" / "train_features.csv"
    df = pd.read_csv(train_path)
    y = df["annual_turnover"].to_numpy(dtype=float)
    X = df.drop(columns=["annual_turnover", "registration_number"], errors="ignore")
    X_cat, _ = _prepare_catboost_matrices(X, X)

    components: Dict[int, np.ndarray] = {}
    for seed in OUTER_SEEDS:
        oof_file = ARTIFACTS_DIR / "winner_replication" / f"e04_challenger_oof_{seed}.csv"
        if not oof_file.exists():
            raise FileNotFoundError(f"Missing OOF file for seed {seed}: {oof_file}")
        oof_df = pd.read_csv(oof_file)
        components[seed] = {
            "ridge": oof_df["ridge_v1"].to_numpy(dtype=float),
            "elasticnet": oof_df["elasticnet_v1"].to_numpy(dtype=float),
            "wr01": oof_df["ridge_wr01"].to_numpy(dtype=float),
            "s05": oof_df["prediction"].to_numpy(dtype=float),
        }

    cat_cols = list(X_cat.select_dtypes(include=["object", "string", "category"]).columns)
    return X_cat, y, components, cat_cols


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _diagnostic_metrics(actual: np.ndarray, prediction: np.ndarray) -> Dict[str, float]:
    residual = actual - prediction
    order = np.argsort(actual)
    top_n = max(1, int(np.ceil(len(actual) * 0.10)))
    return {
        "mae": float(np.mean(np.abs(residual))),
        "medae": float(np.median(np.abs(residual))),
        "top10_rmse": _rmse(actual[order[-top_n:]], prediction[order[-top_n:]]),
        "bottom90_rmse": _rmse(actual[order[:-top_n]], prediction[order[:-top_n]]),
        "bias": float(np.mean(residual)),
    }


def debug_frozen_catboost(X: pd.DataFrame, y: np.ndarray, cat_cols: List[str]) -> Dict[str, Any]:
    """Run the frozen CatBoost config in the E05B code path and log timings/fold RMSEs."""
    print("\nP0 — DEBUG FIRST")
    print(f"  features: {X.shape[1]} columns")
    print(f"  categorical columns: {len(cat_cols)}")
    print(f"  sample categorical: {cat_cols[:10]}")
    print(f"  date columns present: {len(X.select_dtypes(include=['datetime64[ns]', 'datetimetz']).columns)}")

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics: List[Dict[str, Any]] = []
    started = time.perf_counter()
    for fold_idx, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        X_tr = X.iloc[tr_idx].copy(); X_va = X.iloc[va_idx].copy()
        y_tr = y[tr_idx]; y_va = y[va_idx]
        for col in cat_cols:
            X_tr[col] = X_tr[col].astype(str)
            X_va[col] = X_va[col].astype(str)

        fit_start = time.perf_counter()
        model = CatBoostRegressor(
            iterations=2000,
            learning_rate=0.03,
            depth=6,
            random_state=42,
            allow_writing_files=False,
            verbose=False,
            loss_function="RMSE",
            od_wait=150,
        )
        model.fit(X_tr, y_tr, cat_features=cat_cols, verbose=False)
        fit_time = time.perf_counter() - fit_start

        pred_start = time.perf_counter()
        pred = model.predict(X_va)
        pred_time = time.perf_counter() - pred_start

        fold_rmse = _rmse(y_va, pred)
        fold_metrics.append({
            "fold": fold_idx,
            "fold_rmse": fold_rmse,
            "fit_time_sec": fit_time,
            "predict_time_sec": pred_time,
        })
        print(f"  fold {fold_idx}: RMSE={fold_rmse:,.0f} | fit={fit_time:.2f}s | pred={pred_time:.2f}s")

    total_runtime = time.perf_counter() - started
    report = {
        "feature_count": int(X.shape[1]),
        "cat_feature_count": int(len(cat_cols)),
        "datetime_feature_count": int(len(X.select_dtypes(include=['datetime64[ns]', 'datetimetz']).columns)),
        "fold_metrics": fold_metrics,
        "mean_fold_rmse": float(np.mean([m["fold_rmse"] for m in fold_metrics])),
        "runtime_seconds": float(total_runtime),
    }
    print(f"  mean fold RMSE: {report['mean_fold_rmse']:,.0f}")
    print(f"  total runtime: {report['runtime_seconds']:.2f}s")
    return report


def suggest_candidate_params(trial: optuna.Trial) -> Dict[str, Any]:
    """Small bounded search as requested by the recovery spec."""
    return {
        "iterations": trial.suggest_int("iterations", 500, 2500),
        "depth": trial.suggest_int("depth", 4, 7),
        "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.06, log=False),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 40.0, log=True),
        "random_strength": trial.suggest_float("random_strength", 0.0, 3.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 3.0),
        "rsm": trial.suggest_float("rsm", 0.70, 1.00),
        "loss_function": "RMSE",
        "allow_writing_files": False,
        "verbose": False,
        "random_state": 42,
        "od_wait": 150,
    }


def evaluate_candidate(params: Dict[str, Any], X: pd.DataFrame, y: np.ndarray, components: Dict[int, Dict[str, np.ndarray]], cat_cols: List[str]) -> Dict[str, Any]:
    """Evaluate a CatBoost candidate on 5-fold OOF and the S05 replacement blend."""
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cat_oof = np.zeros_like(y, dtype=float)
    for tr_idx, va_idx in kf.split(X):
        X_tr = X.iloc[tr_idx].copy(); X_va = X.iloc[va_idx].copy()
        y_tr = y[tr_idx]
        for col in cat_cols:
            X_tr[col] = X_tr[col].astype(str)
            X_va[col] = X_va[col].astype(str)
        model = CatBoostRegressor(**params)
        model.fit(X_tr, y_tr, cat_features=cat_cols, verbose=False)
        cat_oof[va_idx] = model.predict(X_va)

    ridge = components[7]["ridge"]
    elastic = components[7]["elasticnet"]
    wr01 = components[7]["wr01"]
    s05 = components[7]["s05"]

    blended = (
        WEIGHTS["catboost"] * cat_oof
        + WEIGHTS["ridge"] * ridge
        + WEIGHTS["elasticnet"] * elastic
        + WEIGHTS["ridge_wr01"] * wr01
    )

    s05_replacement_rmse = _rmse(y, blended)
    cat_rmse = _rmse(y, cat_oof)
    return {
        "candidate_params": params,
        "catboost_oof_rmse": cat_rmse,
        "replacement_rmse": s05_replacement_rmse,
        "delta_vs_s05": float(s05_replacement_rmse - BASELINE_S05_OOF_RMSE),
        "mae": float(np.mean(np.abs(y - blended))),
        "residual_corr_wr01": float(np.corrcoef(y - cat_oof, y - wr01)[0, 1]),
        "residual_corr_ridge": float(np.corrcoef(y - cat_oof, y - ridge)[0, 1]),
        "s05_rmse": _rmse(y, s05),
    }


def run_recovery() -> Dict[str, Any]:
    """Full E05B recovery execution according to the spec."""
    EXPERIMENTS_DIR.mkdir(parents=True, exist_ok=True)
    X, y, components, cat_cols = load_feature_matrix()
    debug_report = debug_frozen_catboost(X, y, cat_cols)

    results: List[Dict[str, Any]] = []
    best_trial: Dict[str, Any] | None = None
    study = optuna.create_study(direction="minimize")

    def objective(trial: optuna.Trial) -> float:
        nonlocal best_trial
        params = suggest_candidate_params(trial)
        eval_result = evaluate_candidate(params, X, y, components, cat_cols)
        score = eval_result["replacement_rmse"]
        eval_result["trial"] = trial.number
        eval_result["objective"] = float(score)
        results.append(eval_result)
        print(f"  trial {trial.number}: replacement_rmse={score:,.0f} | catboost={eval_result['catboost_oof_rmse']:,.0f} | delta={eval_result['delta_vs_s05']:+,.0f}")
        if best_trial is None or score < best_trial["objective"]:
            best_trial = eval_result
        if len(results) >= MAX_SUCCESS_TRIALS:
            raise optuna.exceptions.TrialState.CANCEL
        return score

    try:
        study.optimize(objective, n_trials=MAX_SUCCESS_TRIALS, show_progress_bar=False)
    except Exception:
        pass

    candidates_df = pd.DataFrame(results)
    candidates_df = candidates_df.sort_values("replacement_rmse").head(3).reset_index(drop=True)
    candidates_df.to_csv(EXPERIMENTS_DIR / "e05b_recovery_candidates.csv", index=False)

    confirmation_rows: List[Dict[str, Any]] = []
    for _, row in candidates_df.iterrows():
        params = row["candidate_params"]
        for seed in CONFIRMATION_SEEDS:
            kf = KFold(n_splits=5, shuffle=True, random_state=seed)
            cat_oof = np.zeros_like(y, dtype=float)
            for tr_idx, va_idx in kf.split(X):
                X_tr = X.iloc[tr_idx].copy(); X_va = X.iloc[va_idx].copy()
                y_tr = y[tr_idx]
                for col in cat_cols:
                    X_tr[col] = X_tr[col].astype(str)
                    X_va[col] = X_va[col].astype(str)
                model = CatBoostRegressor(**params)
                model.fit(X_tr, y_tr, cat_features=cat_cols, verbose=False)
                cat_oof[va_idx] = model.predict(X_va)
            replacement = (
                WEIGHTS["catboost"] * cat_oof
                + WEIGHTS["ridge"] * components[seed]["ridge"]
                + WEIGHTS["elasticnet"] * components[seed]["elasticnet"]
                + WEIGHTS["ridge_wr01"] * components[seed]["wr01"]
            )
            s05 = components[seed]["s05"]
            confirmation_rows.append({
                "seed": seed,
                "candidate_params": params,
                "candidate_catboost_rmse": _rmse(y, cat_oof),
                "s05_rmse": _rmse(y, s05),
                "candidate_s05_replacement_rmse": _rmse(y, replacement),
                "paired_delta": float(_rmse(y, replacement) - _rmse(y, s05)),
                "mae": float(np.mean(np.abs(y - replacement))),
                "top10_rmse": float(np.sqrt(np.mean((y - replacement)[np.argsort(y)[-max(1, int(np.ceil(len(y)*0.10))) :]] ** 2))),
                "bottom90_rmse": float(np.sqrt(np.mean((y - replacement)[np.argsort(y)[:-max(1, int(np.ceil(len(y)*0.10)))]] ** 2))),
                "residual_corr_wr01": float(np.corrcoef(y - cat_oof, y - components[seed]["wr01"])[0, 1]),
            })

    confirmation_df = pd.DataFrame(confirmation_rows)
    confirmation_df.to_csv(EXPERIMENTS_DIR / "e05b_recovery_confirmation.csv", index=False)

    mean_paired_delta = float(confirmation_df["paired_delta"].mean())
    seeds_improved = int((confirmation_df["paired_delta"] < 0).sum())
    promote = (mean_paired_delta <= PROMOTION_THRESHOLD) and (seeds_improved >= 2)
    decision = {
        "experiment": "E05B Recovery",
        "status": "PROMOTE" if promote else "REJECT",
        "break_rule": "mean improvement vs S05 >= ₹50K and at least 2/3 seeds improve",
        "baseline_s05_oof_rmse": float(BASELINE_S05_OOF_RMSE),
        "mean_paired_delta": mean_paired_delta,
        "promotion_threshold": float(PROMOTION_THRESHOLD),
        "seeds_improved": seeds_improved,
        "total_confirmation_seeds": len(CONFIRMATION_SEEDS),
        "top_candidates": candidates_df.to_dict(orient="records"),
        "confirmation_rows": confirmation_df.to_dict(orient="records"),
        "debug_runtime_summary": debug_report,
        "created_at_utc": pd.Timestamp.utcnow().isoformat(timespec="seconds"),
    }
    if promote:
        decision["recommendation"] = "Promote the leading CatBoost candidate to a genuine model challenger; do not submit automatically."
    else:
        decision["recommendation"] = "Archive the incremental CatBoost branch and pivot to a structurally different model architecture."

    (EXPERIMENTS_DIR / "e05b_recovery_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


if __name__ == "__main__":
    print("E05B recovery workflow")
    decision = run_recovery()
    print(json.dumps(decision, indent=2))
