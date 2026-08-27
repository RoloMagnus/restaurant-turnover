"""
Single centralized feature pipeline.

CRITICAL: this module is the ONLY place cleaning/imputation/encoding logic
may be implemented. Notebooks and main.py must call FeaturePipeline and must
never reimplement cleaning or feature logic locally - otherwise train and
submission features can silently diverge.

Usage:
    pipeline = FeaturePipeline()
    train_feats = pipeline.fit_transform(train_raw)   # fit stats on train only
    pipeline.save()                                    # persist fitted state
    ...
    pipeline = FeaturePipeline.load()                  # in another notebook/script
    test_feats = pipeline.transform(test_raw)          # reuse train-fitted stats
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from src import config, cleaning, features

NUMERIC_IMPUTE_COLS = [
    "facebook_popularity_quotient", "instagram_popularity_quotient", "restaurant_tier",
    "order_wait_time", "staff_responsiveness", "value_for_money", "hygiene_rating",
    "food_rating", "overall_restaurant_rating", "live_music_rating", "comedy_gigs_rating",
    "value_deals_rating", "live_sports_rating", "ambience", "lively", "service",
    "comfortability", "privacy",
]

CATEGORICAL_COLS = [
    "city_raw", "city_clean", "primary_city", "state",
    "restaurant_location", "endorsed_by", "restaurant_type", "restaurant_theme",
    "opening_era",
]

PIPELINE_STATE_PATH = config.MODELS_DIR / "pipeline_state.joblib"


class FeaturePipeline:
    """Stateful feature pipeline: fit statistics on train, reuse (never refit) on test."""

    def __init__(
        self,
        opening_era_boundaries: tuple[int, int, int] = config.OPENING_ERA_BOUNDARIES,
    ):
        self.opening_era_boundaries = opening_era_boundaries
        self.rating_medians_: dict[str, float] = {}
        self.category_maps_: dict[str, dict[str, int]] = {}
        self.city_frequencies_: dict[str, int] = {}
        self.feature_columns_: list[str] = []
        self.is_fitted: bool = False

    def fit(self, train_df: pd.DataFrame) -> "FeaturePipeline":
        df = self._base_transform(train_df)

        self.city_frequencies_ = (
            df[config.PRIMARY_CITY_COLUMN].value_counts().astype(int).to_dict()
        )
        self.rating_medians_ = {
            col: df[col].median() for col in NUMERIC_IMPUTE_COLS if col in df.columns
        }
        self.category_maps_ = {
            col: {cat: i for i, cat in enumerate(df[col].astype("category").cat.categories)}
            for col in CATEGORICAL_COLS if col in df.columns
        }

        df = self._apply_fitted_steps(df)
        self.feature_columns_ = [
            column
            for column in df.columns
            if column not in (
                config.INTERNAL_TARGET,
                config.INTERNAL_ID_COL,
                config.INTERNAL_CITY_COLUMN,
            )
        ]
        self.is_fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.is_fitted:
            raise RuntimeError("FeaturePipeline must be fit (or loaded) before calling transform().")
        df = self._base_transform(df)
        df = self._apply_fitted_steps(df)

        for missing_col in [c for c in self.feature_columns_ if c not in df.columns]:
            df[missing_col] = np.nan

        keep_cols = [
            column
            for column in (config.INTERNAL_TARGET, config.INTERNAL_ID_COL)
            if column in df.columns
        ]
        return df[keep_cols + self.feature_columns_]

    def fit_transform(self, train_df: pd.DataFrame) -> pd.DataFrame:
        self.fit(train_df)
        return self.transform(train_df)

    def _base_transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Stateless cleaning/feature construction shared by fit and transform."""
        df = cleaning.normalize_column_names(df)
        df = cleaning.add_city_clean(df)
        df = cleaning.parse_dates(df)
        df = features.add_missingness_features(df)
        df = features.add_opening_date_features(
            df,
            era_boundaries=self.opening_era_boundaries,
        )
        df = features.split_cuisines(df)
        return df

    def _apply_fitted_steps(self, df: pd.DataFrame) -> pd.DataFrame:
        """Steps depending on statistics learned during fit()."""
        df = df.copy()
        df["city_frequency"] = (
            df[config.PRIMARY_CITY_COLUMN].map(self.city_frequencies_).fillna(0).astype(int)
        )
        for threshold in config.CITY_RARE_THRESHOLDS:
            df[f"city_is_rare_le_{threshold}"] = (
                df["city_frequency"] <= threshold
            ).astype("int8")
        df["city_is_rare"] = df[
            f"city_is_rare_le_{config.CITY_PRIMARY_RARE_THRESHOLD}"
        ]
        for col, median in self.rating_medians_.items():
            if col in df.columns:
                df[col] = df[col].fillna(median).astype(float)

        for col, mapping in self.category_maps_.items():
            if col in df.columns:
                df[f"{col}_encoded"] = (
                    df[col].astype("object").map(mapping).fillna(-1).astype(int)
                )

        return df

    def save(self, path: Path = PIPELINE_STATE_PATH) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: Path = PIPELINE_STATE_PATH) -> "FeaturePipeline":
        return joblib.load(path)
