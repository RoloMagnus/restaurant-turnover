"""
Stateless, row-level type/format fixes only (no statistics learned from data).

Any cleaning step that depends on statistics fit from the training set (e.g.
median imputation, category encoding) belongs in src/pipeline.py, NOT here -
otherwise train/test can be cleaned inconsistently.
"""
import re

import pandas as pd
from rapidfuzz import fuzz, process

from src import config


def _snake_case_column_name(column: object) -> str:
    normalized = re.sub(r"[^0-9a-zA-Z]+", "_", str(column).strip()).strip("_").lower()
    return config.COLUMN_NAME_MAP.get(str(column), normalized)


def _validate_rename(mapping: dict[object, str]) -> None:
    destinations = list(mapping.values())
    collisions = {
        destination for destination in destinations if destinations.count(destination) > 1
    }
    if collisions:
        raise ValueError(f"Column rename would overwrite existing columns: {sorted(collisions)}")


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with every header converted to its canonical snake_case name."""
    mapping = {column: _snake_case_column_name(column) for column in df.columns}
    _validate_rename(mapping)
    return df.rename(columns=mapping).copy()


def restore_original_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy with known canonical names mapped to preferred external headers."""
    mapping = {
        column: config.ORIGINAL_COLUMN_NAME_MAP.get(column, column)
        for column in df.columns
    }
    _validate_rename(mapping)
    return df.rename(columns=config.ORIGINAL_COLUMN_NAME_MAP).copy()


def normalize_city_values(
    city: pd.Series,
    aliases: dict[str, str] | None = None,
) -> pd.Series:
    """Normalize city text and apply only manually approved aliases."""
    normalized = (
        city.astype("string")
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", " ", regex=True)
    )
    normalized = normalized.mask(normalized.isin(config.MISSING_CITY_CODES), "unknown")
    normalized = normalized.fillna("unknown")
    return normalized.replace(config.CITY_ALIASES if aliases is None else aliases)


def add_city_clean(df: pd.DataFrame) -> pd.DataFrame:
    """Add complementary city representations without losing the raw value."""
    if config.INTERNAL_CITY_COLUMN not in df.columns:
        raise KeyError(f"Missing required city column: {config.INTERNAL_CITY_COLUMN}")
    df = df.copy()
    df[config.CITY_RAW_FEATURE] = df[config.INTERNAL_CITY_COLUMN].astype("string")

    normalized = normalize_city_values(df[config.INTERNAL_CITY_COLUMN], aliases={})
    alias_clean = normalized.replace(config.CITY_ALIASES)
    components = normalized.map(config.CITY_COMPONENTS)
    is_compound = components.notna()

    df[config.CLEAN_CITY_COLUMN] = alias_clean
    df.loc[is_compound, config.CLEAN_CITY_COLUMN] = components[is_compound].map("|".join)

    df[config.PRIMARY_CITY_COLUMN] = alias_clean
    df.loc[is_compound, config.PRIMARY_CITY_COLUMN] = components[is_compound].map(
        lambda values: values[0]
    )

    component_count = normalized.ne("unknown").astype("int8")
    component_count.loc[is_compound] = components[is_compound].map(len).astype("int8")
    df["city_component_count"] = component_count
    df["city_is_compound"] = is_compound.astype("int8")
    df["city_is_region"] = normalized.isin(config.CITY_REGION_VALUES).astype("int8")
    df["city_is_alias"] = normalized.ne(alias_clean).astype("int8")
    df[config.STATE_COLUMN] = normalized.map(config.CITY_STATE_HINTS).fillna("unknown")
    return df


def generate_city_candidate_matches(
    city: pd.Series,
    minimum_similarity: float = 80.0,
) -> pd.DataFrame:
    """Return nearest fuzzy matches for review; this never changes city values."""
    normalized = normalize_city_values(city, aliases={})
    counts = normalized.value_counts()
    names = [name for name in counts.index if name != "unknown"]
    rows = []
    for raw_city in names:
        candidates = [candidate for candidate in names if candidate != raw_city]
        match = process.extractOne(raw_city, candidates, scorer=fuzz.ratio)
        if match is not None and match[1] >= minimum_similarity:
            rows.append(
                {
                    "Raw City": raw_city,
                    "Candidate": match[0],
                    "Similarity": float(match[1]),
                    "Count": int(counts[raw_city]),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["Raw City", "Candidate", "Similarity", "Count"],
    ).sort_values(["Similarity", "Count", "Raw City"], ascending=[False, False, True])


def parse_dates(df: pd.DataFrame, col: str = config.INTERNAL_DATE_COLUMN) -> pd.DataFrame:
    """Strictly parse dates after rejecting malformed or impossible values."""
    if col not in df.columns:
        raise KeyError(f"Missing required date column: {col}")

    df = df.copy()
    parsed = pd.to_datetime(df[col], format="%d-%m-%Y", errors="coerce")
    invalid = df[col].notna() & parsed.isna()
    if invalid.any():
        examples = df.loc[invalid, col].astype(str).drop_duplicates().head(5).tolist()
        raise ValueError(
            f"Column {col!r} contains {int(invalid.sum())} malformed or impossible "
            f"date value(s); examples: {examples}"
        )
    df[col] = parsed
    return df
