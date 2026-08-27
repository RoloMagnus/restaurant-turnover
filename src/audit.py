"""Reproducible raw-data quality reporting without mutating source data."""
from __future__ import annotations

from difflib import SequenceMatcher
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src import config

RARE_MAX_COUNT = 5
RARE_MAX_FRACTION = 0.01
MISSPELLING_SIMILARITY = 0.90


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, (pd.Timestamp, Path)):
        return str(value)
    if pd.isna(value):
        return None
    raise TypeError(f"Cannot serialize {type(value).__name__}")


def build_schema_report(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize raw schema and numeric distributions for every column."""
    rows: list[dict[str, Any]] = []
    for column in df.columns:
        series = df[column]
        numeric = is_numeric_dtype(series)
        is_date = column in config.DATE_COLUMNS
        date_values = pd.to_datetime(series, format="%d-%m-%Y", errors="coerce") if is_date else None
        rows.append(
            {
                "column": column,
                "dtype": str(series.dtype),
                "semantic_type": "date" if is_date else ("numeric" if numeric else "categorical"),
                "non_null_count": int(series.notna().sum()),
                "missing_count": int(series.isna().sum()),
                "missing_pct": float(series.isna().mean() * 100),
                "unique_values": int(series.nunique(dropna=True)),
                "min": date_values.min() if is_date else (series.min() if numeric else np.nan),
                "max": date_values.max() if is_date else (series.max() if numeric else np.nan),
                "mean": series.mean() if numeric else np.nan,
                "median": series.median() if numeric else np.nan,
                "std": series.std() if numeric else np.nan,
                "invalid_date_count": int((series.notna() & date_values.isna()).sum()) if is_date else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def _categorical_columns(df: pd.DataFrame) -> list[str]:
    columns = df.select_dtypes(include=["object", "category", "string"]).columns.tolist()
    return [column for column in columns if column not in config.DATE_COLUMNS]


def build_categorical_reports(
    df: pd.DataFrame,
    rare_max_count: int = RARE_MAX_COUNT,
    rare_max_fraction: float = RARE_MAX_FRACTION,
    misspelling_similarity: float = MISSPELLING_SIMILARITY,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build categorical summaries, level frequencies, and variant candidates."""
    summary_rows: list[dict[str, Any]] = []
    level_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []

    for column in _categorical_columns(df):
        values = df[column].dropna().astype(str)
        counts = values.value_counts(dropna=False)
        fractions = counts / len(df)

        for category, count in counts.items():
            level_rows.append(
                {
                    "column": column,
                    "category": category,
                    "count": int(count),
                    "frequency_pct": float(fractions.loc[category] * 100),
                    "rare_count_le_5": bool(count <= rare_max_count),
                    "rare_frequency_lt_1pct": bool(fractions.loc[category] < rare_max_fraction),
                }
            )

        whitespace_groups: dict[str, set[str]] = {}
        case_groups: dict[str, set[str]] = {}
        normalized_examples: dict[str, set[str]] = {}
        for value in sorted(values.unique()):
            whitespace_key = _normalize_whitespace(value)
            whitespace_groups.setdefault(whitespace_key, set()).add(value)
            case_groups.setdefault(whitespace_key.casefold(), set()).add(whitespace_key)
            normalized_examples.setdefault(whitespace_key.casefold(), set()).add(value)
            if value != whitespace_key:
                issue_rows.append(
                    {
                        "column": column,
                        "issue_type": "whitespace_variant",
                        "value_a": value,
                        "value_b": whitespace_key,
                        "similarity": 1.0,
                    }
                )

        whitespace_variant_groups = [
            sorted(group) for group in whitespace_groups.values() if len(group) > 1
        ]
        for group in whitespace_variant_groups:
            issue_rows.append(
                {
                    "column": column,
                    "issue_type": "whitespace_variant_group",
                    "value_a": json.dumps(group, ensure_ascii=True),
                    "value_b": _normalize_whitespace(group[0]),
                    "similarity": 1.0,
                }
            )

        case_variant_groups = [sorted(group) for group in case_groups.values() if len(group) > 1]
        for group in case_variant_groups:
            issue_rows.append(
                {
                    "column": column,
                    "issue_type": "case_variant_group",
                    "value_a": json.dumps(group, ensure_ascii=True),
                    "value_b": group[0].casefold(),
                    "similarity": 1.0,
                }
            )

        misspelling_pairs: list[dict[str, Any]] = []
        normalized_values = sorted(normalized_examples)
        for value_a, value_b in combinations(normalized_values, 2):
            similarity = SequenceMatcher(None, value_a, value_b).ratio()
            if similarity >= misspelling_similarity:
                pair = {
                    "value_a": sorted(normalized_examples[value_a])[0],
                    "value_b": sorted(normalized_examples[value_b])[0],
                    "similarity": similarity,
                }
                misspelling_pairs.append(pair)
                issue_rows.append(
                    {
                        "column": column,
                        "issue_type": "possible_misspelling",
                        **pair,
                    }
                )

        rare_by_count = counts[counts <= rare_max_count]
        rare_by_fraction = counts[fractions < rare_max_fraction]
        top_category = counts.index[0] if not counts.empty else None
        top_count = int(counts.iloc[0]) if not counts.empty else 0
        summary_rows.append(
            {
                "column": column,
                "unique_count": int(values.nunique()),
                "most_common_category": top_category,
                "most_common_frequency": top_count,
                "most_common_frequency_pct": float(top_count / len(df) * 100),
                "rare_categories_count_le_5": json.dumps(rare_by_count.index.tolist(), ensure_ascii=True),
                "rare_categories_frequency_lt_1pct": json.dumps(
                    rare_by_fraction.index.tolist(), ensure_ascii=True
                ),
                "whitespace_variant_groups": json.dumps(whitespace_variant_groups, ensure_ascii=True),
                "case_variant_groups": json.dumps(case_variant_groups, ensure_ascii=True),
                "possible_misspellings": json.dumps(misspelling_pairs, ensure_ascii=True),
            }
        )

    summary = pd.DataFrame(summary_rows)
    levels = pd.DataFrame(level_rows)
    issues = pd.DataFrame(
        issue_rows,
        columns=["column", "issue_type", "value_a", "value_b", "similarity"],
    )
    if not levels.empty:
        levels = levels.sort_values(["column", "count", "category"], ascending=[True, True, True])
    if not issues.empty:
        issues = issues.sort_values(["column", "issue_type", "value_a", "value_b"])
    return summary, levels, issues


def build_schema_comparison(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Compare raw train/test column presence and dtypes."""
    rows = []
    for column in sorted(set(train.columns) | set(test.columns)):
        rows.append(
            {
                "column": column,
                "in_train": column in train.columns,
                "in_test": column in test.columns,
                "train_dtype": str(train[column].dtype) if column in train.columns else None,
                "test_dtype": str(test[column].dtype) if column in test.columns else None,
                "dtype_match": (
                    str(train[column].dtype) == str(test[column].dtype)
                    if column in train.columns and column in test.columns
                    else False
                ),
            }
        )
    return pd.DataFrame(rows)


def build_duplicate_summary(train: pd.DataFrame) -> dict[str, int]:
    predictor_columns = [
        column
        for column in train.columns
        if column not in {config.ID_COL, config.TARGET}
    ]
    return {
        "full_row_duplicates": int(train.duplicated().sum()),
        "duplicates_excluding_identifier": int(
            train.drop(columns=config.DROP_COLUMNS).duplicated().sum()
        ),
        "duplicate_predictor_vectors": int(train[predictor_columns].duplicated().sum()),
        "duplicate_identifiers": int(train[config.ID_COL].duplicated().sum()),
    }


def build_identifier_diagnostics(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, Any]:
    train_ids = pd.to_numeric(train[config.ID_COL], errors="coerce")
    test_ids = pd.to_numeric(test[config.ID_COL], errors="coerce")
    target = pd.to_numeric(train[config.TARGET], errors="coerce")
    overlap = set(train_ids.dropna()) & set(test_ids.dropna())
    return {
        "identifier": config.ID_COL,
        "model_status": "excluded",
        "drop_columns": config.DROP_COLUMNS,
        "submission_status": "retained_for_submission_only",
        "train_unique_count": int(train_ids.nunique()),
        "test_unique_count": int(test_ids.nunique()),
        "train_min": train_ids.min(),
        "train_max": train_ids.max(),
        "test_min": test_ids.min(),
        "test_max": test_ids.max(),
        "train_test_overlap_count": len(overlap),
        "pearson_correlation_with_target": train_ids.corr(target, method="pearson"),
        "spearman_correlation_with_target": train_ids.corr(target, method="spearman"),
        "interpretation": "Diagnostic only; correlation does not justify using the identifier.",
    }


def generate_data_quality_report(
    train: pd.DataFrame,
    test: pd.DataFrame,
    output_dir: Path = config.DATA_QUALITY_DIR,
    rare_max_count: int = RARE_MAX_COUNT,
    rare_max_fraction: float = RARE_MAX_FRACTION,
    misspelling_similarity: float = MISSPELLING_SIMILARITY,
) -> dict[str, Any]:
    """Generate all Phase 1 reports and return their in-memory results."""
    output_dir.mkdir(parents=True, exist_ok=True)

    schema = build_schema_report(train)
    categorical_summary, categorical_levels, categorical_issues = build_categorical_reports(
        train,
        rare_max_count=rare_max_count,
        rare_max_fraction=rare_max_fraction,
        misspelling_similarity=misspelling_similarity,
    )
    schema_comparison = build_schema_comparison(train, test)
    duplicates = build_duplicate_summary(train)
    identifier = build_identifier_diagnostics(train, test)
    schema_differences = schema_comparison.loc[
        ~(schema_comparison["in_train"] & schema_comparison["in_test"] & schema_comparison["dtype_match"])
    ]

    tables = {
        "schema_report.csv": schema,
        "categorical_summary.csv": categorical_summary,
        "categorical_levels.csv": categorical_levels,
        "categorical_issues.csv": categorical_issues,
        "train_test_schema_comparison.csv": schema_comparison,
    }
    for filename, table in tables.items():
        table.to_csv(output_dir / filename, index=False)

    summary = {
        "report_version": 1,
        "raw_data_unchanged": True,
        "environment": {
            "python_version": sys.version.split()[0],
            "pandas_version": pd.__version__,
        },
        "source_files": {
            "train": {"name": config.TRAIN_PATH.name, "sha256": _sha256(config.TRAIN_PATH)},
            "test": {"name": config.TEST_PATH.name, "sha256": _sha256(config.TEST_PATH)},
        },
        "train": {"rows": len(train), "columns": len(train.columns)},
        "test": {"rows": len(test), "columns": len(test.columns)},
        "target": config.TARGET,
        "candidate_predictor_count": len(train.columns) - 2,
        "categorical_detection": "pandas object/category/string dtypes excluding configured date columns",
        "thresholds": {
            "rare_max_count": rare_max_count,
            "rare_max_fraction": rare_max_fraction,
            "possible_misspelling_similarity": misspelling_similarity,
        },
        "train_test_schema_differences": schema_differences.to_dict(orient="records"),
        "duplicates": duplicates,
        "identifier_diagnostics": identifier,
        "outputs": sorted(tables),
    }
    with (output_dir / "data_quality_summary.json").open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2, default=_json_default)

    return {
        "schema": schema,
        "categorical_summary": categorical_summary,
        "categorical_levels": categorical_levels,
        "categorical_issues": categorical_issues,
        "schema_comparison": schema_comparison,
        "summary": summary,
    }
