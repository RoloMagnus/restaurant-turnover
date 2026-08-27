"""Model definitions/factories."""
import numpy as np
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge

from src import config


def get_lightgbm(**kwargs):
    params = dict(random_state=config.RANDOM_STATE, n_estimators=1000)
    params.update(kwargs)
    return LGBMRegressor(**params)


def get_xgboost(**kwargs):
    params = dict(random_state=config.RANDOM_STATE, n_estimators=1000)
    params.update(kwargs)
    return XGBRegressor(**params)


def get_catboost(**kwargs):
    params = dict(random_state=config.RANDOM_STATE, iterations=1000, verbose=False)
    params.update(kwargs)
    return CatBoostRegressor(**params)


def get_ols(**kwargs):
    params = {}
    params.update(kwargs)
    return LinearRegression(**params)


def get_ridge(**kwargs):
    params = dict(random_state=config.RANDOM_STATE)
    params.update(kwargs)
    return Ridge(**params)


def get_elasticnet(**kwargs):
    params = dict(random_state=config.RANDOM_STATE, max_iter=10_000)
    params.update(kwargs)
    return ElasticNet(**params)


def get_extratrees(**kwargs):
    params = dict(
        random_state=config.RANDOM_STATE,
        n_estimators=1000,
        n_jobs=-1,
    )
    params.update(kwargs)
    return ExtraTreesRegressor(**params)


def get_extratrees_classifier(**kwargs):
    params = dict(
        random_state=config.RANDOM_STATE,
        n_estimators=100,
        n_jobs=-1,
        class_weight="balanced",
    )
    params.update(kwargs)
    return ExtraTreesClassifier(**params)


def get_catboost_classifier(**kwargs):
    params = dict(
        random_state=config.RANDOM_STATE,
        iterations=50,
        depth=5,
        learning_rate=0.05,
        verbose=False,
        thread_count=4,
        loss_function="Logloss",
    )
    params.update(kwargs)
    return CatBoostClassifier(**params)


def mean_baseline(y_train, n_samples: int) -> np.ndarray:
    return np.full(shape=n_samples, fill_value=float(np.mean(y_train)))


def median_baseline(y_train, n_samples: int) -> np.ndarray:
    return np.full(shape=n_samples, fill_value=float(np.median(y_train)))


def suggest_catboost_params(trial):
    return {
        "iterations": trial.suggest_int("iterations", 500, 3000),
        "depth": trial.suggest_int("depth", 4, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 30.0),
        "random_strength": trial.suggest_float("random_strength", 0.0, 5.0),
        "bagging_temperature": trial.suggest_float("bagging_temperature", 0.0, 5.0),
        "rsm": trial.suggest_float("rsm", 0.6, 1.0),
        "loss_function": "RMSE",
        "verbose": False,
        "random_state": config.RANDOM_STATE,
    }


def suggest_xgboost_params(trial):
    return {
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 20.0),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 10.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1.0, 30.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "n_estimators": trial.suggest_int("n_estimators", 500, 5000),
        "random_state": config.RANDOM_STATE,
    }


def suggest_lightgbm_params(trial):
    return {
        "num_leaves": trial.suggest_int("num_leaves", 7, 63),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 100),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.08, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.6, 1.0),
        "bagging_fraction": trial.suggest_float("bagging_fraction", 0.6, 1.0),
        "lambda_l1": trial.suggest_float("lambda_l1", 0.0, 10.0),
        "lambda_l2": trial.suggest_float("lambda_l2", 0.0, 30.0),
        "n_estimators": trial.suggest_int("n_estimators", 500, 3000),
        "random_state": config.RANDOM_STATE,
    }


def suggest_ridge_alpha(trial):
    return trial.suggest_float("alpha", 1e-3, 1e4, log=True)


def suggest_elasticnet_params(trial):
    return {
        "alpha": trial.suggest_float("alpha", 1e-4, 1e2, log=True),
        "l1_ratio": trial.suggest_float("l1_ratio", 0.05, 0.95),
    }


def suggest_extratrees_params(trial):
    max_depth_choice = trial.suggest_categorical("max_depth", [None, 6, 8, 10, 12, 16, 20])
    return {
        "n_estimators": trial.suggest_int("n_estimators", 500, 1500),
        "max_depth": max_depth_choice,
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        "random_state": config.RANDOM_STATE,
        "n_jobs": -1,
    }
