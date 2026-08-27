"""Main training script."""
from __future__ import annotations

from datetime import datetime, timezone
import argparse
import json

import joblib
import numpy as np
import pandas as pd

from src import config, data, ensemble, experiments, models, oof, submission, tuning
from src.pipeline import FeaturePipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Restaurant turnover modeling pipeline")
    parser.add_argument("--mode", choices=["dev", "confirm"], default="dev")
    parser.add_argument("--target-transform", choices=["raw", "log1p", "yeojohnson"], default="raw")
    parser.add_argument("--run-optuna", action="store_true")
    parser.add_argument("--n-trials", type=int, default=20)
    return parser.parse_args()


def _fit_model_for_test_prediction(model_factory, model_params, X_train, y_train, X_test):
    model = model_factory(**model_params)
    if model.__class__.__name__.lower().startswith("catboost"):
        cat_features = [
            index
            for index, dtype in enumerate(X_train.dtypes)
            if str(dtype) in {"object", "string", "category"}
        ]
        model.fit(X_train, y_train, cat_features=cat_features, verbose=False)
    else:
        model.fit(X_train, y_train)
    return model.predict(X_test), model


def _prepare_model_matrices(X_train: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode categoricals and impute missing values using train-only statistics."""
    X_tr = X_train.copy()
    X_te = X_test.copy()

    cat_cols = X_tr.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for col in cat_cols:
        train_cat = X_tr[col].astype("string").fillna("<MISSING>")
        categories = pd.Index(sorted(train_cat.unique().tolist()))
        mapping = {v: i for i, v in enumerate(categories)}
        X_tr[col] = train_cat.map(mapping).fillna(-1).astype(int)
        X_te[col] = X_te[col].astype("string").fillna("<MISSING>").map(mapping).fillna(-1).astype(int)

    dt_cols = X_tr.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    for col in dt_cols:
        tr_num = X_tr[col].view("int64").astype(float)
        te_num = X_te[col].view("int64").astype(float)
        tr_num[tr_num < 0] = np.nan
        te_num[te_num < 0] = np.nan
        X_tr[col] = tr_num
        X_te[col] = te_num

    for col in X_tr.columns:
        if X_tr[col].isna().any() or X_te[col].isna().any():
            median = pd.to_numeric(X_tr[col], errors="coerce").median()
            if pd.isna(median):
                median = 0.0
            X_tr[col] = pd.to_numeric(X_tr[col], errors="coerce").fillna(median)
            X_te[col] = pd.to_numeric(X_te[col], errors="coerce").fillna(median)

    return X_tr, X_te


def _prepare_catboost_matrices(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep categoricals as strings for CatBoost and impute numeric columns."""
    X_tr = X_train.copy()
    X_te = X_test.copy()
    cat_cols = X_tr.select_dtypes(include=["object", "string", "category"]).columns.tolist()
    for col in cat_cols:
        X_tr[col] = X_tr[col].astype("string").fillna("<MISSING>").astype(str)
        X_te[col] = X_te[col].astype("string").fillna("<MISSING>").astype(str)

    dt_cols = X_tr.select_dtypes(include=["datetime64[ns]", "datetimetz"]).columns.tolist()
    for col in dt_cols:
        X_tr[col] = X_tr[col].view("int64").astype(float)
        X_te[col] = X_te[col].view("int64").astype(float)

    for col in X_tr.columns:
        if col in cat_cols:
            continue
        median = pd.to_numeric(X_tr[col], errors="coerce").median()
        median = 0.0 if pd.isna(median) else median
        X_tr[col] = pd.to_numeric(X_tr[col], errors="coerce").fillna(median)
        X_te[col] = pd.to_numeric(X_te[col], errors="coerce").fillna(median)
    return X_tr, X_te


def _run_constant_baseline_cv(X_train, y_train, strategy: str, mode: str):
    seeds = (config.RANDOM_STATE,) if mode == "dev" else tuple(config.REPEATED_CV_SEEDS)
    repeated = []
    fold_rows = []
    oof_pred = np.zeros(len(y_train), dtype=float)
    hits = np.zeros(len(y_train), dtype=int)
    oof_fold_ids = np.full(len(y_train), -1, dtype=int)

    for seed in seeds:
        splits, _ = tuning.validation.get_target_stratified_splits(
            X=X_train,
            y=y_train,
            n_splits=config.N_FOLDS,
            random_state=seed,
            q=config.TARGET_STRAT_BINS,
        )
        for fold_idx, (trn_idx, val_idx) in enumerate(splits):
            y_tr = y_train.iloc[trn_idx]
            if strategy == "mean":
                pred = models.mean_baseline(y_tr, len(val_idx))
            else:
                pred = models.median_baseline(y_tr, len(val_idx))

            oof_pred[val_idx] += pred
            hits[val_idx] += 1
            if seed == seeds[0]:
                oof_fold_ids[val_idx] = fold_idx

            fold_rows.append(
                {
                    "seed": int(seed),
                    "fold": int(fold_idx),
                    "fold_rmse": float(tuning.metrics.rmse(y_train.iloc[val_idx], pred)),
                    "n_train": int(len(trn_idx)),
                    "n_valid": int(len(val_idx)),
                }
            )

    oof_pred = oof_pred / np.where(hits == 0, 1, hits)
    diag = tuning.metrics.diagnostic_metrics(y_train.to_numpy(), oof_pred, [r["fold_rmse"] for r in fold_rows])
    return {
        "mode": mode,
        "seeds": list(seeds),
        "oof_prediction": oof_pred,
        "oof_fold_ids": oof_fold_ids,
        "fold_scores": [r["fold_rmse"] for r in fold_rows],
        "fold_details": pd.DataFrame(fold_rows),
        "diagnostics": diag,
    }


def _register_experiment(
    experiment_id: str,
    mode: str,
    model_name: str,
    target_transform: str,
    X_train: pd.DataFrame,
    result: dict,
    notes: str,
):
    d = result["diagnostics"]
    row = {
        "experiment_id": experiment_id,
        "phase": "12-19",
        "mode": mode,
        "model_name": model_name,
        "target_transform": target_transform,
        "featureset_version": "phase10_candidate",
        "n_features": int(X_train.shape[1]),
        "cv_protocol": f"{config.N_FOLDS}fold_target_stratified",
        "seeds": experiments.stringify_seeds(result["seeds"]),
        "oof_rmse": d.get("oof_rmse"),
        "mae": d.get("mae"),
        "medae": d.get("medae"),
        "r2": d.get("r2"),
        "residual_bias": d.get("residual_bias"),
        "fold_rmse_mean": d.get("fold_rmse_mean"),
        "fold_rmse_std": d.get("fold_rmse_std"),
        "top10_rmse": d.get("top10_rmse"),
        "bottom90_rmse": d.get("bottom90_rmse"),
        "notes": notes,
    }
    experiments.append_result(row)


def run_pipeline(mode: str, target_transform: str, run_optuna: bool, n_trials: int) -> None:
    print("[1/8] Loading data...")
    train_raw = data.load_train()
    test_raw = data.load_test()

    print("[2/8] Building features with fitted pipeline...")
    fp = FeaturePipeline().fit(train_raw)
    train_df = fp.transform(train_raw)
    test_df = fp.transform(test_raw)

    target_col = config.INTERNAL_TARGET
    X_train = train_df.drop(columns=[target_col, config.INTERNAL_ID_COL], errors="ignore")
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[config.INTERNAL_ID_COL], errors="ignore").copy()
    X_train, X_test = _prepare_model_matrices(X_train, X_test)
    X_train_cat, X_test_cat = _prepare_catboost_matrices(
        train_df.drop(columns=[target_col, config.INTERNAL_ID_COL], errors="ignore"),
        test_df.drop(columns=[config.INTERNAL_ID_COL], errors="ignore"),
    )

    data.save_processed(train_df, "train_features.csv")
    data.save_processed(test_df, "test_features.csv")
    fp.save(config.MODELS_DIR / "pipeline_state.joblib")

    print("[3/8] Running baselines and candidate model CV...")
    runs: list[dict] = []

    baseline_mean = _run_constant_baseline_cv(X_train, y_train, strategy="mean", mode=mode)
    runs.append({"model_name": "baseline_mean", "params": {}, "result": baseline_mean, "factory": None})

    baseline_median = _run_constant_baseline_cv(X_train, y_train, strategy="median", mode=mode)
    runs.append({"model_name": "baseline_median", "params": {}, "result": baseline_median, "factory": None})

    linear_candidates = [
        ("ols", models.get_ols, {}),
        ("ridge", models.get_ridge, {"alpha": 10.0}),
        ("elasticnet", models.get_elasticnet, {"alpha": 0.1, "l1_ratio": 0.2}),
    ]
    for model_name, factory, params in linear_candidates:
        result = tuning.run_repeated_cv(
            model_factory=factory,
            model_params=params,
            X=X_train,
            y=y_train,
            mode=mode,
            target_transform=target_transform,
        )
        runs.append({"model_name": model_name, "params": params, "result": result, "factory": factory})

    champion_candidates = [
        ("catboost", models.get_catboost, {"iterations": 2000, "learning_rate": 0.03, "depth": 6}),
        (
            "xgboost",
            models.get_xgboost,
            {
                "n_estimators": 2000,
                "learning_rate": 0.03,
                "max_depth": 4,
                "subsample": 0.9,
                "colsample_bytree": 0.9,
            },
        ),
        (
            "lightgbm",
            models.get_lightgbm,
            {
                "n_estimators": 2000,
                "learning_rate": 0.03,
                "num_leaves": 31,
                "max_depth": 6,
            },
        ),
        ("extratrees", models.get_extratrees, {"n_estimators": 1200, "max_depth": 16}),
    ]

    for model_name, factory, params in champion_candidates:
        model_X_train = X_train_cat if model_name == "catboost" else X_train
        result = tuning.run_repeated_cv(
            model_factory=factory,
            model_params=params,
            X=model_X_train,
            y=y_train,
            mode=mode,
            target_transform=target_transform,
        )
        runs.append({"model_name": model_name, "params": params, "result": result, "factory": factory})

    if run_optuna:
        print("[4/8] Running Optuna tuning for champion families...")
        for tune_name in ["catboost", "xgboost", "lightgbm", "ridge", "elasticnet", "extratrees"]:
            study = tuning.run_optuna(
                model_name=tune_name,
                X=X_train,
                y=y_train,
                n_trials=n_trials,
                mode=mode,
                target_transform=target_transform,
                study_name=f"{tune_name}_{mode}_{target_transform}",
            )
            best_params = study.best_params
            if tune_name == "catboost":
                factory = models.get_catboost
            elif tune_name == "xgboost":
                factory = models.get_xgboost
            elif tune_name == "lightgbm":
                factory = models.get_lightgbm
            elif tune_name == "ridge":
                factory = models.get_ridge
            elif tune_name == "elasticnet":
                factory = models.get_elasticnet
            else:
                factory = models.get_extratrees

            tuned_result = tuning.run_repeated_cv(
                model_factory=factory,
                model_params=best_params,
                X=X_train,
                y=y_train,
                mode=mode,
                target_transform=target_transform,
            )
            runs.append(
                {
                    "model_name": f"{tune_name}_optuna",
                    "params": best_params,
                    "result": tuned_result,
                    "factory": factory,
                }
            )

    print("[5/8] Persisting experiment rows and OOF outputs...")
    experiment_stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    oof_frames = []
    leaderboard_rows = []

    for run in runs:
        model_name = run["model_name"]
        result = run["result"]
        diag = result["diagnostics"]

        experiment_id = f"{experiment_stamp}_{mode}_{target_transform}_{model_name}"
        _register_experiment(
            experiment_id=experiment_id,
            mode=mode,
            model_name=model_name,
            target_transform=target_transform,
            X_train=X_train,
            result=result,
            notes=json.dumps(run["params"]),
        )

        val_folds = result.get("oof_fold_ids", np.full(len(X_train), -1, dtype=int))
        oof_frame = oof.build_oof_frame(
            registration_numbers=train_raw[config.ID_COL].values,
            fold_ids=val_folds,
            actual=y_train.values,
            prediction=result["oof_prediction"],
            model_name=model_name,
            experiment_id=experiment_id,
        )
        oof_filename = f"oof_{experiment_id}.csv"
        oof.save_oof_frame(oof_frame, oof_filename)
        oof_frames.append(oof_frame)

        leaderboard_rows.append(
            {
                "experiment_id": experiment_id,
                "model_name": model_name,
                "oof_rmse": float(diag["oof_rmse"]),
                "mae": float(diag["mae"]),
                "fold_rmse_std": float(diag.get("fold_rmse_std", np.nan)),
            }
        )

    leaderboard = pd.DataFrame(leaderboard_rows).sort_values("oof_rmse", ascending=True).reset_index(drop=True)
    leaderboard.to_csv(config.EXPERIMENTS_DIR / f"leaderboard_{experiment_stamp}.csv", index=False)

    print("[6/8] Computing ensemble diagnostics...")
    best_three = leaderboard.head(3)["model_name"].tolist()
    best_map = {row["model_name"]: next(r["result"]["oof_prediction"] for r in runs if r["model_name"] == row["model_name"]) for _, row in leaderboard.head(3).iterrows()}

    if len(best_map) >= 2:
        weight_search = ensemble.search_weighted_ensemble(y_train.to_numpy(), best_map, step=0.05)
        ensemble_row = {
            "experiment_id": f"{experiment_stamp}_{mode}_{target_transform}_weighted_ensemble",
            "model_name": "weighted_ensemble",
            "oof_rmse": float(weight_search["rmse"]),
            "mae": float(tuning.metrics.mae(y_train.to_numpy(), weight_search["prediction"])),
            "fold_rmse_std": np.nan,
        }
        leaderboard = pd.concat([leaderboard, pd.DataFrame([ensemble_row])], ignore_index=True)

    all_oof = pd.concat(oof_frames, ignore_index=True)
    all_oof.to_csv(config.OOF_DIR / f"oof_all_models_{experiment_stamp}.csv", index=False)
    res_corr = ensemble.residual_correlation_matrix(all_oof)
    res_corr.to_csv(config.OOF_DIR / f"residual_corr_{experiment_stamp}.csv")

    print("[7/8] Selecting champion and training for test prediction...")
    leaderboard = leaderboard.sort_values("oof_rmse", ascending=True).reset_index(drop=True)
    champion_name = leaderboard.iloc[0]["model_name"]

    champion_run = next((r for r in runs if r["model_name"] == champion_name), None)
    if champion_run is None or champion_run["factory"] is None:
        # Fallback if a pure baseline won; choose best trainable model.
        trainable = [r for r in runs if r["factory"] is not None]
        champion_run = min(trainable, key=lambda r: r["result"]["diagnostics"]["oof_rmse"])
        champion_name = champion_run["model_name"]

    transform = tuning.get_transform(target_transform)
    y_fit = transform.forward(y_train.to_numpy())
    fit_X_train = X_train_cat if champion_name == "catboost" else X_train
    fit_X_test = X_test_cat if champion_name == "catboost" else X_test
    test_pred_trans, champion_model = _fit_model_for_test_prediction(
        champion_run["factory"],
        champion_run["params"],
        fit_X_train,
        y_fit,
        fit_X_test,
    )
    test_prediction = transform.inverse(test_pred_trans)

    joblib.dump(
        {
            "model_name": champion_name,
            "params": champion_run["params"],
            "target_transform": target_transform,
            "model": champion_model,
        },
        config.MODELS_DIR / "champion_model.joblib",
    )

    print("[8/8] Building submission with QA gate...")
    sub_df = submission.build_submission(test_raw, test_prediction)
    submission_path = config.SUBMISSION_DIR / f"submission_{experiment_stamp}.csv"
    submission.write_submission(sub_df, submission_path, expected_rows=len(test_raw))

    print(f"Champion: {champion_name}")
    print(f"OOF RMSE: {leaderboard.iloc[0]['oof_rmse']:.6f}")
    print(f"Submission: {submission_path}")


def main() -> None:
    args = parse_args()
    run_pipeline(
        mode=args.mode,
        target_transform=args.target_transform,
        run_optuna=args.run_optuna,
        n_trials=args.n_trials,
    )


if __name__ == "__main__":
    main()
