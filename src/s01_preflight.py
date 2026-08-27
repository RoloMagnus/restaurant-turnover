"""Strict provenance and schema preflight for Submission S01."""
from __future__ import annotations

from datetime import datetime, timezone
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from src import config, data


FROZEN_FEATURE_PIPELINE = "processed_v1"
FROZEN_PREDICTORS = [
    "cuisine", "restaurant_location", "opening_day_of_restaurant",
    "facebook_popularity_quotient", "endorsed_by", "instagram_popularity_quotient",
    "fire_audit", "liquor_license_obtained", "situated_in_a_multi_complex",
    "dedicated_parking", "open_sitting_available", "staff_responsiveness",
    "comfortability", "restaurant_tier", "restaurant_type", "restaurant_theme",
    "restaurant_zomato_rating", "restaurant_city_tier", "order_wait_time",
    "value_for_money", "hygiene_rating", "food_rating", "overall_restaurant_rating",
    "live_music_rating", "comedy_gigs_rating", "value_deals_rating",
    "live_sports_rating", "ambience", "lively", "service", "privacy",
    "facebook_missing", "instagram_missing", "overall_rating_missing",
    "ambience_missing", "tier_missing", "has_live_music", "has_comedy",
    "has_value_deals", "has_live_sports", "opening_year", "opening_month",
    "opening_quarter", "opening_day", "opening_day_of_week", "restaurant_age_months",
    "restaurant_age_years", "opening_era", "cuisine_count", "city_raw", "city_clean",
    "primary_city", "city_component_count", "city_is_compound", "city_is_region",
    "city_is_alias", "state", "city_frequency", "city_is_rare_le_1",
    "city_is_rare_le_2", "city_is_rare_le_5", "city_is_rare", "city_raw_encoded",
    "city_clean_encoded", "primary_city_encoded", "state_encoded",
    "restaurant_location_encoded", "endorsed_by_encoded", "restaurant_type_encoded",
    "restaurant_theme_encoded", "opening_era_encoded",
]

MODEL_CONFIGS = {
    "catboost": {
        "iterations": 2000, "learning_rate": 0.03, "depth": 6,
        "random_state": config.RANDOM_STATE, "native_categorical": True,
        "allow_writing_files": False,
    },
    "ridge": {"alpha": 10.0, "random_state": config.RANDOM_STATE},
    "elasticnet": {"alpha": 0.1, "l1_ratio": 0.2, "max_iter": 10000, "random_state": config.RANDOM_STATE},
}
ENSEMBLE_WEIGHTS = {"catboost": 0.50, "ridge": 0.45, "elasticnet": 0.05}


def _assert(condition: bool, message: str, checks: list[dict]) -> None:
    checks.append({"check": message, "passed": bool(condition)})
    if not condition:
        raise AssertionError(message)


def run(output_dir: Path | None = None) -> tuple[Path, Path]:
    output_dir = output_dir or config.EXPERIMENTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    checks: list[dict] = []
    failures: list[str] = []

    train = pd.read_csv(config.PROCESSED_DIR / "train_features.csv")
    test = pd.read_csv(config.PROCESSED_DIR / "test_features.csv")
    phase10 = pd.read_csv(config.PROCESSED_DIR / "train_features_phase10_candidate.csv")
    oof_path = config.OOF_DIR / "oof_all_models_20260826_021644.csv"
    oof = pd.read_csv(oof_path) if oof_path.exists() else pd.DataFrame()

    target = config.INTERNAL_TARGET
    identifier = config.INTERNAL_ID_COL
    train_predictors = [column for column in train.columns if column not in [target, identifier]]
    test_predictors = [column for column in test.columns if column not in [identifier]]

    def check(condition, message):
        try:
            _assert(condition, message, checks)
        except AssertionError as exc:
            failures.append(str(exc))

    check(train_predictors == test_predictors, "Exact train/test predictor names and order match")
    check(len(train_predictors) == 71, "Frozen processed_v1 predictor count is 71")
    check(target not in train_predictors and identifier not in train_predictors, "Target and ID excluded from predictors")
    check(list(train.columns).index(identifier) >= 0, "Train ID column exists")
    check(list(test.columns).index(identifier) >= 0, "Test ID column exists")
    check(train[identifier].is_unique and test[identifier].is_unique, "Train and test IDs are unique")
    check(len(set(train[identifier]) & set(test[identifier])) == 0, "Train/test IDs do not overlap")
    check(train[identifier].tolist() == phase10["Registration Number"].tolist(), "Processed train and Phase 10 IDs have identical order")
    check(all(str(train[column].dtype) == str(test[column].dtype) for column in train_predictors), "Train/test predictor dtypes match")

    if not oof.empty:
        check(oof["model_name"].nunique() == 9, "OOF contains nine historical model blocks")
        check(all(len(group) == len(train) for _, group in oof.groupby("model_name")), "Each OOF model block has 3493 rows")
        check(all(group["Registration Number"].tolist() == train[identifier].tolist() for _, group in oof.groupby("model_name")), "Each OOF model block follows processed train ID order")
        check(set(oof["model_name"]) >= set(ENSEMBLE_WEIGHTS), "OOF contains all frozen blend component models")
    else:
        failures.append("OOF artifact missing")

    submission_candidates = [
        config.SUBMISSIONS_DIR / "S01_frozen_v1_blend.csv",
        config.SUBMISSIONS_DIR / "S01_frozen_v1_blend_rolusmagnus.csv",
    ]
    submission_path = next((path for path in submission_candidates if path.exists()), submission_candidates[0])
    check(submission_path.exists(), "S01 frozen blend submission file exists")
    if submission_path.exists():
        s01 = pd.read_csv(submission_path)
        check(s01.columns.tolist() == [config.ID_COL, config.TARGET], "S01 schema matches external submission schema")
        check(s01[config.ID_COL].tolist() == data.load_test()[config.ID_COL].tolist(), "S01 IDs exactly follow raw test order")
        check(len(s01) == len(test), "S01 row count matches test row count")
        check(np.isfinite(s01[config.TARGET]).all() and (s01[config.TARGET] > 0).all(), "S01 predictions are finite and positive")
        prediction_range = {"min": float(s01[config.TARGET].min()), "max": float(s01[config.TARGET].max()), "mean": float(s01[config.TARGET].mean())}
    else:
        prediction_range = None

    manifest = {
        "submission_id": "S01",
        "feature_pipeline": FROZEN_FEATURE_PIPELINE,
        "predictor_count": len(train_predictors),
        "predictor_names": train_predictors,
        "target": target,
        "id": identifier,
        "catboost_config": MODEL_CONFIGS["catboost"],
        "catboost_production_iterations_rule": "fixed_manifest_value_no_early_stopping",
        "ridge_config": MODEL_CONFIGS["ridge"],
        "elasticnet_config": MODEL_CONFIGS["elasticnet"],
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "oof_rmse": 20097389.205713525,
        "phase10_status": "challenger_v2_unvalidated",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    manifest_path = output_dir / "frozen_v1_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    component_paths = {
        "catboost": next((path for path in [
            config.SUBMISSIONS_DIR / "S01_catboost_predictions.csv",
            config.SUBMISSIONS_DIR / "S02_catboost_predictions_rolusmagnus.csv",
        ] if path.exists()), config.SUBMISSIONS_DIR / "S01_catboost_predictions.csv"),
        "ridge": next((path for path in [
            config.SUBMISSIONS_DIR / "S01_ridge_predictions.csv",
            config.SUBMISSIONS_DIR / "S04_ridge_predictions_rolusmagnus.csv",
        ] if path.exists()), config.SUBMISSIONS_DIR / "S01_ridge_predictions.csv"),
        "elasticnet": next((path for path in [
            config.SUBMISSIONS_DIR / "S01_elasticnet_predictions.csv",
            config.SUBMISSIONS_DIR / "S03_elasticnet_predictions_rolusmagnus.csv",
        ] if path.exists()), config.SUBMISSIONS_DIR / "S01_elasticnet_predictions.csv"),
    }
    component_frames = {}
    for name, path in component_paths.items():
        check(path.exists(), f"S01 {name} component prediction file exists")
        if path.exists():
            component_frames[name] = pd.read_csv(path)
            check(
                component_frames[name][config.ID_COL].tolist() == data.load_test()[config.ID_COL].tolist(),
                f"S01 {name} component IDs exactly follow test order",
            )

    if len(component_frames) == 3 and submission_path.exists():
        expected_blend = sum(
            ENSEMBLE_WEIGHTS[name] * component_frames[name][config.TARGET].to_numpy(float)
            for name in ENSEMBLE_WEIGHTS
        )
        actual_blend = pd.read_csv(submission_path)[config.TARGET].to_numpy(float)
        check(
            np.allclose(actual_blend, expected_blend, rtol=1e-12, atol=1e-6),
            "S01 blend equals 0.50 CatBoost + 0.45 Ridge + 0.05 ElasticNet",
        )
        manifest["prediction_summary"] = {
            name: {
                "mean": float(frame[config.TARGET].mean()),
                "std": float(frame[config.TARGET].std(ddof=0)),
                "min": float(frame[config.TARGET].min()),
                "max": float(frame[config.TARGET].max()),
            }
            for name, frame in component_frames.items()
        }
        manifest["prediction_summary"]["frozen_v1_blend"] = {
            "mean": float(actual_blend.mean()),
            "std": float(actual_blend.std(ddof=0)),
            "min": float(actual_blend.min()),
            "max": float(actual_blend.max()),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    if submission_path.exists():
        manifest["submission_sha256"] = hashlib.sha256(submission_path.read_bytes()).hexdigest()
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    report = {
        "submission_id": "S01",
        "status": "PASS" if not failures else "FAIL",
        "failures": failures,
        "train_shape": list(train.shape),
        "test_shape": list(test.shape),
        "phase10_shape": list(phase10.shape),
        "oof_shape": list(oof.shape),
        "train_predictor_count": len(train_predictors),
        "test_predictor_count": len(test_predictors),
        "train_predictors": train_predictors,
        "test_predictors": test_predictors,
        "model_configs": MODEL_CONFIGS,
        "ensemble_weights": ENSEMBLE_WEIGHTS,
        "prediction_range": prediction_range,
        "checks": checks,
        "submission_path": str(submission_path),
        "manifest_path": str(manifest_path),
        "submission_sha256": manifest.get("submission_sha256"),
    }
    report_path = output_dir / "S01_preflight_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path, manifest_path


if __name__ == "__main__":
    report_path, manifest_path = run()
    print(report_path)
    print(manifest_path)
