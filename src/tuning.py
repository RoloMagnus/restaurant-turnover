"""Tuning and repeated-CV training orchestration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import optuna
import pandas as pd
from sklearn.preprocessing import PowerTransformer

from src import config, metrics, models, validation


ModelBuilder = Callable[[dict], object]


@dataclass
class TransformBundle:
    name: str
    forward: Callable[[np.ndarray], np.ndarray]
    inverse: Callable[[np.ndarray], np.ndarray]


def get_transform(name: str) -> TransformBundle:
    name = name.lower()
    if name == "raw":
        return TransformBundle("raw", lambda y: y, lambda y: y)
    if name == "log1p":
        return TransformBundle("log1p", np.log1p, np.expm1)
    if name == "yeojohnson":
        pt = PowerTransformer(method="yeo-johnson", standardize=False)

        def _forward(y):
            return pt.fit_transform(np.asarray(y).reshape(-1, 1)).ravel()

        def _inverse(y):
            return pt.inverse_transform(np.asarray(y).reshape(-1, 1)).ravel()

        return TransformBundle("yeojohnson", _forward, _inverse)
    raise ValueError(f"Unknown target transform: {name}")


def _fit_predict_single_fold(model, X_train, y_train, X_valid):
    model.fit(X_train, y_train)
    return model.predict(X_valid)


def _fit_predict_booster_family(model, X_train, y_train, X_valid, y_valid):
    if hasattr(model, "fit") and model.__class__.__name__.lower().startswith("catboost"):
        cat_features = [
            index
            for index, dtype in enumerate(X_train.dtypes)
            if str(dtype) in {"object", "string", "category"}
        ]
        model.fit(
            X_train,
            y_train,
            cat_features=cat_features,
            eval_set=(X_valid, y_valid),
            use_best_model=True,
            verbose=False,
        )
        return model.predict(X_valid)

    if hasattr(model, "fit") and model.__class__.__name__.lower().startswith("xgb"):
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], verbose=False)
        return model.predict(X_valid)

    if hasattr(model, "fit") and model.__class__.__name__.lower().startswith("lgbm"):
        model.fit(X_train, y_train, eval_set=[(X_valid, y_valid)], eval_metric="rmse")
        return model.predict(X_valid)

    return _fit_predict_single_fold(model, X_train, y_train, X_valid)


def run_repeated_cv(
    model_factory: Callable[..., object],
    model_params: dict,
    X: pd.DataFrame,
    y: pd.Series,
    mode: str = "dev",
    target_transform: str = "raw",
    seeds: tuple[int, ...] | None = None,
) -> dict:
    if seeds is None:
        seeds = (config.RANDOM_STATE,) if mode == "dev" else tuple(config.REPEATED_CV_SEEDS)

    repeated = validation.get_repeated_target_stratified_splits(
        X=X,
        y=y,
        seeds=seeds,
        n_splits=config.N_FOLDS,
        q=config.TARGET_STRAT_BINS,
    )

    transform = get_transform(target_transform)
    oof_pred = np.zeros(len(y), dtype=float)
    oof_hits = np.zeros(len(y), dtype=int)
    oof_fold_ids = np.full(len(y), -1, dtype=int)
    fold_scores: list[float] = []
    fold_rows: list[dict] = []

    for repeat_bundle in repeated:
        seed = repeat_bundle["seed"]
        for fold_idx, (trn_idx, val_idx) in enumerate(repeat_bundle["splits"]):
            X_tr = X.iloc[trn_idx]
            X_va = X.iloc[val_idx]
            y_tr_raw = y.iloc[trn_idx].to_numpy()
            y_va_raw = y.iloc[val_idx].to_numpy()

            y_tr_trans = transform.forward(y_tr_raw)
            model = model_factory(**model_params)
            pred_trans = _fit_predict_booster_family(model, X_tr, y_tr_trans, X_va, transform.forward(y_va_raw))
            pred_raw = transform.inverse(pred_trans)

            oof_pred[val_idx] += pred_raw
            oof_hits[val_idx] += 1
            if seed == seeds[0]:
                oof_fold_ids[val_idx] = fold_idx

            fold_rmse = metrics.rmse(y_va_raw, pred_raw)
            fold_scores.append(fold_rmse)
            fold_rows.append(
                {
                    "seed": int(seed),
                    "fold": int(fold_idx),
                    "fold_rmse": float(fold_rmse),
                    "n_train": int(len(trn_idx)),
                    "n_valid": int(len(val_idx)),
                }
            )

    safe_hits = np.where(oof_hits == 0, 1, oof_hits)
    oof_pred = oof_pred / safe_hits
    diag = metrics.diagnostic_metrics(y.to_numpy(), oof_pred, fold_scores)

    return {
        "mode": mode,
        "seeds": list(seeds),
        "oof_prediction": oof_pred,
        "oof_fold_ids": oof_fold_ids,
        "fold_scores": fold_scores,
        "fold_details": pd.DataFrame(fold_rows),
        "diagnostics": diag,
    }


def run_optuna(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    n_trials: int,
    mode: str = "dev",
    target_transform: str = "raw",
    study_name: str | None = None,
) -> optuna.study.Study:
    model_name = model_name.lower()

    def objective(trial: optuna.Trial) -> float:
        if model_name == "catboost":
            params = models.suggest_catboost_params(trial)
            factory = models.get_catboost
        elif model_name == "xgboost":
            params = models.suggest_xgboost_params(trial)
            factory = models.get_xgboost
        elif model_name == "lightgbm":
            params = models.suggest_lightgbm_params(trial)
            factory = models.get_lightgbm
        elif model_name == "ridge":
            params = {"alpha": models.suggest_ridge_alpha(trial)}
            factory = models.get_ridge
        elif model_name == "elasticnet":
            params = models.suggest_elasticnet_params(trial)
            factory = models.get_elasticnet
        elif model_name == "extratrees":
            params = models.suggest_extratrees_params(trial)
            factory = models.get_extratrees
        else:
            raise ValueError(f"Unsupported model_name for tuning: {model_name}")

        result = run_repeated_cv(
            model_factory=factory,
            model_params=params,
            X=X,
            y=y,
            mode=mode,
            target_transform=target_transform,
        )
        return float(result["diagnostics"]["oof_rmse"])

    study = optuna.create_study(direction="minimize", study_name=study_name)
    study.optimize(objective, n_trials=n_trials)
    return study
