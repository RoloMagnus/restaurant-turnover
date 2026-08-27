"""Generate the E04 challenger submission S05."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd

from src import config, data, models, submission
from src.pipeline import FeaturePipeline
from src.wr01_confirmation import _ridge_frame, _ridge_pipeline
from main import _prepare_catboost_matrices, _prepare_model_matrices

OUTPUT_DIR = config.SUBMISSIONS_DIR
WEIGHTS = {
    "catboost_v1": 0.302,
    "ridge_v1": 0.102,
    "elasticnet_v1": 0.057,
    "ridge_wr01": 0.539,
}


def run(output_dir: Path = OUTPUT_DIR):
    output_dir.mkdir(parents=True, exist_ok=True)
    train_raw = data.load_train()
    test_raw = data.load_test()
    pipeline = FeaturePipeline().fit(train_raw)
    train = pipeline.transform(train_raw)
    test = pipeline.transform(test_raw)
    target = config.INTERNAL_TARGET
    X_train = train.drop(columns=[target, config.INTERNAL_ID_COL], errors="ignore")
    X_test = test.drop(columns=[config.INTERNAL_ID_COL], errors="ignore")
    y = train[target].astype(float).to_numpy()

    X_numeric, X_test_numeric = _prepare_model_matrices(X_train, X_test)
    X_cat, X_test_cat = _prepare_catboost_matrices(X_train, X_test)
    predictions = {}
    timings = {}

    existing_components = {
        "catboost_v1": output_dir / "S02_catboost_predictions_rolusmagnus.csv",
        "elasticnet_v1": output_dir / "S03_elasticnet_predictions_rolusmagnus.csv",
        "ridge_v1": output_dir / "S04_ridge_predictions_rolusmagnus.csv",
    }
    test_ids = test_raw[config.ID_COL].tolist()
    for name, path in existing_components.items():
        if not path.exists():
            raise FileNotFoundError(f"Frozen component required for S05: {path}")
        component = pd.read_csv(path)
        if component.columns.tolist() != [config.ID_COL, config.TARGET]:
            raise ValueError(f"Invalid frozen component schema: {path}")
        if component[config.ID_COL].tolist() != test_ids:
            raise ValueError(f"Frozen component IDs are not in test order: {path}")
        values = component[config.TARGET].to_numpy(float)
        if not np.isfinite(values).all():
            raise ValueError(f"Frozen component contains non-finite predictions: {path}")
        predictions[name] = values
        timings[f"{name}_reuse_seconds"] = 0.0

    start = time.perf_counter()
    wr01 = _ridge_pipeline(_ridge_frame(X_train))
    wr01.fit(_ridge_frame(X_train), np.sqrt(y))
    predictions["ridge_wr01"] = np.square(wr01.predict(_ridge_frame(X_test)))
    timings["ridge_wr01_seconds"] = time.perf_counter() - start

    blend = sum(WEIGHTS[name] * predictions[name] for name in WEIGHTS)
    submission_df = submission.build_submission(test_raw, blend)
    submission_path = output_dir / "S05_E04_challenger_predictions_rolusmagnus.csv"
    submission.write_submission(submission_df, submission_path, expected_rows=len(test_raw))

    component_paths = {}
    for name, prediction in predictions.items():
        path = output_dir / f"S05_{name}_predictions_rolusmagnus.csv"
        pd.DataFrame({config.ID_COL: test_raw[config.ID_COL], config.TARGET: prediction}).to_csv(path, index=False)
        component_paths[name] = str(path)

    metadata = {
        "submission_id": "S05",
        "title": "S05_E04_challenger_predictions_rolusmagnus",
        "experiment": "E04 independent frozen-weight WR01 ensemble confirmation",
        "feature_pipeline": "processed_v1",
        "predictor_count": 71,
        "weights": WEIGHTS,
        "training_method": "reuse_validated_frozen_v1_components_plus_fit_wr01_on_all_processed_v1_training_rows",
        "catboost_iterations": 2000,
        "target_transform": {"ridge_wr01": "sqrt target; raw prediction = square(prediction)"},
        "oof_rmse_reference": 20097389.205713525,
        "submission_file": str(submission_path),
        "component_files": component_paths,
        "rows": len(submission_df),
        "prediction_summary": {
            name: {
                "mean": float(np.mean(prediction)),
                "std": float(np.std(prediction)),
                "min": float(np.min(prediction)),
                "max": float(np.max(prediction)),
            }
            for name, prediction in {**predictions, "e04_blend": blend}.items()
        },
        "sha256": hashlib.sha256(submission_path.read_bytes()).hexdigest(),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "timings_seconds": timings,
        "leaderboard_rmse": None,
        "leaderboard_rank": None,
    }
    metadata_path = output_dir / "S05_E04_metadata.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return submission_path, metadata_path


if __name__ == "__main__":
    for path in run():
        print(path)
