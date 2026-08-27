"""
Stateless feature construction (no statistics learned from data).

Fitted/statistical steps (imputation medians, category encodings) live in
src/pipeline.py so train and test always go through the exact same logic.
"""
import pandas as pd

from src import config

ORDINARY_MISSINGNESS_FLAGS = {
    "facebook_popularity_quotient": "facebook_missing",
    "instagram_popularity_quotient": "instagram_missing",
    "overall_restaurant_rating": "overall_rating_missing",
    "ambience": "ambience_missing",
    "restaurant_tier": "tier_missing",
}

STRUCTURAL_AVAILABILITY_FLAGS = {
    "live_music_rating": "has_live_music",
    "comedy_gigs_rating": "has_comedy",
    "value_deals_rating": "has_value_deals",
    "live_sports_rating": "has_live_sports",
}


def add_missingness_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add ordinary-null and structural-availability indicators before imputation."""
    required_columns = set(ORDINARY_MISSINGNESS_FLAGS) | set(
        STRUCTURAL_AVAILABILITY_FLAGS
    )
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        raise KeyError(f"Missing required columns for missingness features: {missing_columns}")

    df = df.copy()
    for column, flag in ORDINARY_MISSINGNESS_FLAGS.items():
        df[flag] = df[column].isna().astype("int8")
    for column, flag in STRUCTURAL_AVAILABILITY_FLAGS.items():
        df[flag] = df[column].notna().astype("int8")
    return df


def add_opening_date_features(
    df: pd.DataFrame,
    ref_col: str = config.INTERNAL_DATE_COLUMN,
    reference_date: str = config.AGE_REFERENCE_DATE,
    era_boundaries: tuple[int, int, int] = config.OPENING_ERA_BOUNDARIES,
) -> pd.DataFrame:
    """Add deterministic calendar, restaurant-age, and opening-era features."""
    if ref_col not in df.columns:
        raise KeyError(f"Missing required date column: {ref_col}")
    if tuple(sorted(era_boundaries)) != era_boundaries or len(set(era_boundaries)) != 3:
        raise ValueError("era_boundaries must contain three unique ascending years")

    df = df.copy()
    reference = pd.Timestamp(reference_date)
    future = df[ref_col].gt(reference)
    if future.any():
        examples = df.loc[future, ref_col].drop_duplicates().head(5).dt.date.tolist()
        raise ValueError(
            f"Column {ref_col!r} contains {int(future.sum())} date(s) after the fixed "
            f"reference date {reference.date()}; examples: {examples}"
        )

    opening = df[ref_col].dt
    df["opening_year"] = opening.year
    df["opening_month"] = opening.month
    df["opening_quarter"] = opening.quarter
    df["opening_day"] = opening.day
    df["opening_day_of_week"] = opening.dayofweek

    age_months = (
        (reference.year - opening.year) * 12
        + reference.month
        - opening.month
        - (reference.day < opening.day).astype("Int64")
    )
    df["restaurant_age_months"] = age_months
    df["restaurant_age_years"] = age_months / 12.0

    first, second, third = era_boundaries
    df["opening_era"] = pd.cut(
        df["opening_year"],
        bins=[-float("inf"), first - 1, second - 1, third - 1, float("inf")],
        labels=[
            f"pre_{first}",
            f"{first}_{second - 1}",
            f"{second}_{third - 1}",
            f"{third}_plus",
        ],
    )
    return df


def split_cuisines(df: pd.DataFrame, col: str = "cuisine") -> pd.DataFrame:
    df = df.copy()
    df["cuisine_count"] = df[col].fillna("").apply(lambda x: len([c for c in x.split(",") if c]))
    return df


TAIL_INTERACTION_DEFINITIONS = {
    "theme_type": ("restaurant_theme", "restaurant_type"),
    "theme_location": ("restaurant_theme", "restaurant_location"),
    "type_location": ("restaurant_type", "restaurant_location"),
    "multi_complex_tier": ("situated_in_a_multi_complex", "restaurant_tier"),
    "multi_complex_theme": ("situated_in_a_multi_complex", "restaurant_theme"),
    "multi_complex_type": ("situated_in_a_multi_complex", "restaurant_type"),
    "liquor_theme": ("liquor_license_obtained", "restaurant_theme"),
    "liquor_type": ("liquor_license_obtained", "restaurant_type"),
    "party_hub_theme": ("party_hub", "restaurant_theme"),
    "party_hub_type": ("party_hub", "restaurant_type"),
    "party_hub_tier": ("party_hub", "restaurant_tier"),
    "arabian_bar": ("arabian", "bar"),
    "arabian_party_hub": ("arabian", "party_hub"),
    "arabian_not_multi_complex": ("arabian", "not_multi_complex"),
    "arabian_bar_party_hub": ("arabian", "bar", "party_hub"),
}


def add_tail_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add requested tail-study crosses without applying any target-based adjustment."""
    result = df.copy()
    text_columns = [
        column for column in ("restaurant_theme", "restaurant_type", "restaurant_location")
        if column in result.columns
    ]
    text = result[text_columns].astype("string").fillna("unknown")
    combined_text = text.agg("|".join, axis=1).str.lower()
    result["party_hub"] = combined_text.str.contains("party|club|pub|bar|lounge", regex=True).astype("int8")
    result["arabian"] = combined_text.str.contains("arabian", regex=False).astype("int8")
    result["bar"] = combined_text.str.contains("bar", regex=False).astype("int8")
    multi_complex = result["situated_in_a_multi_complex"] if "situated_in_a_multi_complex" in result else pd.Series(0, index=result.index)
    result["not_multi_complex"] = 1 - pd.to_numeric(
        multi_complex, errors="coerce"
    ).fillna(0).clip(0, 1).astype("int8")

    for name, columns in TAIL_INTERACTION_DEFINITIONS.items():
        values = []
        for column in columns:
            if column in result.columns:
                values.append(result[column].astype("string").fillna("unknown"))
            else:
                values.append(result[column].astype("string"))
        result[f"tail_interaction_{name}"] = pd.concat(values, axis=1).agg("|".join, axis=1)
    return result


RIDGE_INTERACTION_DEFINITIONS = {
    "type_theme": ("restaurant_type", "restaurant_theme"),
    "type_location": ("restaurant_type", "restaurant_location"),
    "theme_location": ("restaurant_theme", "restaurant_location"),
    "tier_citytier": ("restaurant_tier", "restaurant_city_tier"),
    "type_liquor": ("restaurant_type", "liquor_license_obtained"),
    "theme_liquor": ("restaurant_theme", "liquor_license_obtained"),
    "social_tier": ("social_mean", "restaurant_tier"),
    "social_citytier": ("social_mean", "restaurant_city_tier"),
    "experience_social": ("cx_mean", "social_mean"),
}


def add_ridge_interaction_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add only the approved categorical and business-metric interactions."""
    result = df.copy()
    for name, columns in RIDGE_INTERACTION_DEFINITIONS.items():
        if all(column in result.columns for column in columns):
            first, second = columns
            if pd.api.types.is_numeric_dtype(result[first]) and pd.api.types.is_numeric_dtype(result[second]):
                result[f"ridge_interaction_{name}"] = (
                    pd.to_numeric(result[first], errors="coerce")
                    * pd.to_numeric(result[second], errors="coerce")
                )
            else:
                result[f"ridge_interaction_{name}"] = (
                    result[first].astype("string").fillna("unknown")
                    + "|"
                    + result[second].astype("string").fillna("unknown")
                )
    return result
