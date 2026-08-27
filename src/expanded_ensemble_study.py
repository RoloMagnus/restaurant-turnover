"""Cheap expanded-ensemble study using existing frozen OOF predictions only."""
from __future__ import annotations

from pathlib import Path
import itertools

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from src import config, metrics


BASE_WEIGHTS = {"catboost": 0.50, "ridge": 0.45, "elasticnet": 0.05}
MODELS = ["catboost", "ridge", "elasticnet", "extratrees", "xgboost", "lightgbm"]


def _load():
    path = config.OOF_DIR / "oof_all_models_20260826_021644.csv"
    oof = pd.read_csv(path)
    wide = oof.pivot(index="Registration Number", columns="model_name", values="prediction")
    actual = oof.drop_duplicates("Registration Number").set_index("Registration Number").loc[wide.index, "actual"].to_numpy(float)
    return wide[MODELS], actual


def _optimize(wide: pd.DataFrame, actual: np.ndarray, names: list[str]):
    matrix = wide[names].to_numpy(float)
    objective = lambda weights: metrics.rmse(actual, matrix @ weights) / 1_000_000.0
    result = minimize(
        objective,
        np.full(len(names), 1.0 / len(names)),
        method="SLSQP",
        bounds=[(0.0, 1.0)] * len(names),
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 1000, "ftol": 1e-4},
    )
    weights = np.clip(result.x, 0, 1)
    weights /= weights.sum()
    return float(objective(weights) * 1_000_000.0), dict(zip(names, weights)), bool(result.success)


def run(output_dir: Path | None = None):
    output_dir = output_dir or config.EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    wide, actual = _load()
    base_prediction = sum(BASE_WEIGHTS[name] * wide[name].to_numpy() for name in BASE_WEIGHTS)
    cases = {
        "current_3_model": ["catboost", "ridge", "elasticnet"],
        "plus_extratrees": ["catboost", "ridge", "elasticnet", "extratrees"],
        "plus_xgboost": ["catboost", "ridge", "elasticnet", "xgboost"],
        "plus_extratrees_xgboost": ["catboost", "ridge", "elasticnet", "extratrees", "xgboost"],
        "all_six": MODELS,
    }
    rows = [{
        "case": "current_3_model",
        "optimization": "frozen_weights",
        "rmse": metrics.rmse(actual, base_prediction),
        "delta_vs_frozen_blend": 0.0,
        "success": True,
        **BASE_WEIGHTS,
    }]
    for case, names in cases.items():
        if case == "current_3_model":
            continue
        score, weights, success = _optimize(wide, actual, names)
        rows.append({
            "case": case,
            "optimization": "nonnegative_slsqp",
            "rmse": score,
            "delta_vs_frozen_blend": score - metrics.rmse(actual, base_prediction),
            "success": success,
            **{name: float(weights.get(name, 0.0)) for name in MODELS},
        })
    report = pd.DataFrame(rows).sort_values("rmse").reset_index(drop=True)
    report.to_csv(output_dir / "expanded_ensemble_study.csv", index=False)
    best = report.iloc[0]
    decision = {
        "best_case": best["case"],
        "best_rmse": float(best["rmse"]),
        "frozen_blend_rmse": float(metrics.rmse(actual, base_prediction)),
        "improvement_vs_frozen_blend": float(-best["delta_vs_frozen_blend"]),
        "promotion_threshold": 100_000.0,
        "promote": bool(-best["delta_vs_frozen_blend"] >= 100_000.0),
        "oof_only": True,
        "submission_generated": False,
    }
    (output_dir / "expanded_ensemble_decision.json").write_text(__import__("json").dumps(decision, indent=2), encoding="utf-8")
    return report, decision


if __name__ == "__main__":
    report, decision = run()
    print(report.to_string(index=False))
    print(decision)
