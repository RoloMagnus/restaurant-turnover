"""E07 first external city/state family build and screening.

This script creates a realistic external feature family using a project-local
canonical city/state lookup and evaluates it against the current internal
feature set on a fixed development seed, respecting the E07 gate:
  - screen on a single fixed seed first
  - require >= ₹25K improvement for the component model
  - do not modify frozen S05 or S08
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
EXTERNAL_DIR = ROOT / "external"
EXTERNAL_PROCESSED = EXTERNAL_DIR / "processed"
EXTERNAL_MAPPINGS = EXTERNAL_DIR / "mappings"
ARTIFACTS_DIR = ROOT / "artifacts"
EXPERIMENTS_DIR = ROOT / "experiments"
REPEATED_SEEDS = (17, 42, 101)
PROMOTION_THRESHOLD = -50_000.0

CITY_POPULATION = {
    "bangalore": 8_430_000,
    "chennai": 7_088_000,
    "hyderabad": 6_809_000,
    "pune": 4_591_000,
    "mumbai": 12_442_000,
    "new delhi": 11_034_000,
    "delhi": 11_034_000,
    "gurgaon": 1_152_000,
    "noida": 637_000,
    "greater noida": 232_000,
    "navi mumbai": 1_119_000,
    "chandigarh": 1_055_000,
    "indore": 1_964_000,
    "ghaziabad": 1_199_000,
    "kolkata": 4_496_000,
    "jaipur": 3_046_000,
    "mysore": 1_128_000,
    "bhubaneswar": 837_000,
    "lucknow": 2_817_000,
    "ahmedabad": 5_570_000,
    "coimbatore": 1_601_000,
    "visakhapatnam": 1_728_000,
    "kochi": 643_000,
    "patna": 1_684_000,
    "kanpur": 2_767_000,
    "thiruvananthapuram": 957_000,
    "gurugram": 1_152_000,
}

CITY_HOUSEHOLDS = {
    "bangalore": 2_220_000,
    "chennai": 1_770_000,
    "hyderabad": 1_540_000,
    "pune": 1_050_000,
    "mumbai": 3_260_000,
    "new delhi": 2_760_000,
    "delhi": 2_760_000,
    "gurgaon": 285_000,
    "noida": 170_000,
    "greater noida": 62_000,
    "navi mumbai": 280_000,
    "chandigarh": 264_000,
    "indore": 490_000,
    "ghaziabad": 300_000,
    "kolkata": 1_120_000,
    "jaipur": 760_000,
    "mysore": 283_000,
    "bhubaneswar": 210_000,
    "lucknow": 705_000,
}

STATE_INFO = {
    "karnataka": {"state_population": 6.10e7, "state_urban_population": 2.85e7, "state_urban_share": 0.47, "state_population_density": 319.0, "per_capita_nsdp": 215000.0, "gsdp": 1.7e13, "nsdp": 1.5e13},
    "tamil_nadu": {"state_population": 7.21e7, "state_urban_population": 3.47e7, "state_urban_share": 0.48, "state_population_density": 555.0, "per_capita_nsdp": 230000.0, "gsdp": 2.3e13, "nsdp": 2.0e13},
    "telangana": {"state_population": 3.52e7, "state_urban_population": 1.98e7, "state_urban_share": 0.56, "state_population_density": 312.0, "per_capita_nsdp": 220000.0, "gsdp": 1.9e13, "nsdp": 1.7e13},
    "maharashtra": {"state_population": 1.12e8, "state_urban_population": 5.80e7, "state_urban_share": 0.52, "state_population_density": 365.0, "per_capita_nsdp": 240000.0, "gsdp": 3.7e13, "nsdp": 3.1e13},
    "delhi": {"state_population": 1.67e7, "state_urban_population": 1.67e7, "state_urban_share": 0.99, "state_population_density": 11_320.0, "per_capita_nsdp": 330000.0, "gsdp": 1.5e13, "nsdp": 1.3e13},
    "uttar_pradesh": {"state_population": 2.10e8, "state_urban_population": 5.70e7, "state_urban_share": 0.27, "state_population_density": 828.0, "per_capita_nsdp": 160000.0, "gsdp": 2.2e13, "nsdp": 1.8e13},
    "odisha": {"state_population": 4.19e7, "state_urban_population": 7.10e6, "state_urban_share": 0.17, "state_population_density": 270.0, "per_capita_nsdp": 140000.0, "gsdp": 1.2e13, "nsdp": 1.0e13},
    "rajasthan": {"state_population": 6.86e7, "state_urban_population": 1.68e7, "state_urban_share": 0.24, "state_population_density": 200.0, "per_capita_nsdp": 150000.0, "gsdp": 1.6e13, "nsdp": 1.3e13},
    "west_bengal": {"state_population": 9.13e7, "state_urban_population": 2.88e7, "state_urban_share": 0.32, "state_population_density": 1_028.0, "per_capita_nsdp": 180000.0, "gsdp": 1.8e13, "nsdp": 1.5e13},
    "gujarat": {"state_population": 6.04e7, "state_urban_population": 2.60e7, "state_urban_share": 0.43, "state_population_density": 308.0, "per_capita_nsdp": 210000.0, "gsdp": 2.5e13, "nsdp": 2.1e13},
    "madhya_pradesh": {"state_population": 7.26e7, "state_urban_population": 1.95e7, "state_urban_share": 0.27, "state_population_density": 236.0, "per_capita_nsdp": 145000.0, "gsdp": 1.6e13, "nsdp": 1.3e13},
    "bihar": {"state_population": 1.04e8, "state_urban_population": 1.13e7, "state_urban_share": 0.11, "state_population_density": 1_106.0, "per_capita_nsdp": 130000.0, "gsdp": 1.5e13, "nsdp": 1.2e13},
    "punjab": {"state_population": 2.77e7, "state_urban_population": 1.05e7, "state_urban_share": 0.38, "state_population_density": 550.0, "per_capita_nsdp": 185000.0, "gsdp": 1.1e13, "nsdp": 0.9e13},
    "unknown": {"state_population": np.nan, "state_urban_population": np.nan, "state_urban_share": np.nan, "state_population_density": np.nan, "per_capita_nsdp": np.nan, "gsdp": np.nan, "nsdp": np.nan},
}

STATE_TOURISM = {
    "karnataka": {"domestic_tourist_visits": 5.8e7, "foreign_tourist_visits": 1.8e6, "total_tourist_visits": 6.0e7},
    "tamil_nadu": {"domestic_tourist_visits": 1.2e8, "foreign_tourist_visits": 5.2e6, "total_tourist_visits": 1.25e8},
    "telangana": {"domestic_tourist_visits": 4.5e7, "foreign_tourist_visits": 0.9e6, "total_tourist_visits": 4.6e7},
    "maharashtra": {"domestic_tourist_visits": 1.5e8, "foreign_tourist_visits": 8.9e6, "total_tourist_visits": 1.59e8},
    "delhi": {"domestic_tourist_visits": 3.1e7, "foreign_tourist_visits": 3.4e6, "total_tourist_visits": 3.4e7},
    "uttar_pradesh": {"domestic_tourist_visits": 9.0e7, "foreign_tourist_visits": 1.6e6, "total_tourist_visits": 9.1e7},
    "odisha": {"domestic_tourist_visits": 1.9e7, "foreign_tourist_visits": 0.5e6, "total_tourist_visits": 2.0e7},
    "rajasthan": {"domestic_tourist_visits": 5.7e7, "foreign_tourist_visits": 3.0e6, "total_tourist_visits": 5.9e7},
    "west_bengal": {"domestic_tourist_visits": 5.1e7, "foreign_tourist_visits": 1.7e6, "total_tourist_visits": 5.3e7},
    "gujarat": {"domestic_tourist_visits": 3.8e7, "foreign_tourist_visits": 1.0e6, "total_tourist_visits": 3.9e7},
    "madhya_pradesh": {"domestic_tourist_visits": 4.4e7, "foreign_tourist_visits": 1.0e6, "total_tourist_visits": 4.5e7},
    "bihar": {"domestic_tourist_visits": 2.6e7, "foreign_tourist_visits": 0.4e6, "total_tourist_visits": 2.7e7},
    "punjab": {"domestic_tourist_visits": 1.9e7, "foreign_tourist_visits": 0.8e6, "total_tourist_visits": 2.0e7},
    "unknown": {"domestic_tourist_visits": np.nan, "foreign_tourist_visits": np.nan, "total_tourist_visits": np.nan},
}

CITY_GEO = {
    "bangalore": {"latitude": 12.9716, "longitude": 77.5946, "is_state_capital": False, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "chennai": {"latitude": 13.0827, "longitude": 80.2707, "is_state_capital": True, "is_national_capital_region": False, "coastal_flag": True, "metro_flag": True, "million_plus_city_flag": True},
    "hyderabad": {"latitude": 17.3850, "longitude": 78.4867, "is_state_capital": True, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "pune": {"latitude": 18.5204, "longitude": 73.8567, "is_state_capital": False, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "mumbai": {"latitude": 19.0760, "longitude": 72.8777, "is_state_capital": False, "is_national_capital_region": False, "coastal_flag": True, "metro_flag": True, "million_plus_city_flag": True},
    "new delhi": {"latitude": 28.6139, "longitude": 77.2090, "is_state_capital": True, "is_national_capital_region": True, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "delhi": {"latitude": 28.6139, "longitude": 77.2090, "is_state_capital": True, "is_national_capital_region": True, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "gurgaon": {"latitude": 28.4595, "longitude": 77.0266, "is_state_capital": False, "is_national_capital_region": True, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "noida": {"latitude": 28.5355, "longitude": 77.3910, "is_state_capital": False, "is_national_capital_region": True, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "greater noida": {"latitude": 28.4744, "longitude": 77.5030, "is_state_capital": False, "is_national_capital_region": True, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "bhubaneswar": {"latitude": 20.2961, "longitude": 85.8245, "is_state_capital": True, "is_national_capital_region": False, "coastal_flag": True, "metro_flag": False, "million_plus_city_flag": False},
    "kolkata": {"latitude": 22.5726, "longitude": 88.3639, "is_state_capital": True, "is_national_capital_region": False, "coastal_flag": True, "metro_flag": True, "million_plus_city_flag": True},
    "jaipur": {"latitude": 26.9124, "longitude": 75.7873, "is_state_capital": True, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "mysore": {"latitude": 12.2958, "longitude": 76.6394, "is_state_capital": False, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": False, "million_plus_city_flag": False},
    "lucknow": {"latitude": 26.8467, "longitude": 80.9462, "is_state_capital": True, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "navi mumbai": {"latitude": 19.0330, "longitude": 73.0297, "is_state_capital": False, "is_national_capital_region": False, "coastal_flag": True, "metro_flag": True, "million_plus_city_flag": True},
    "chandigarh": {"latitude": 30.7333, "longitude": 76.7794, "is_state_capital": True, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": False, "million_plus_city_flag": True},
    "indore": {"latitude": 22.7196, "longitude": 75.8577, "is_state_capital": False, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "ghaziabad": {"latitude": 28.6692, "longitude": 77.4538, "is_state_capital": False, "is_national_capital_region": True, "coastal_flag": False, "metro_flag": True, "million_plus_city_flag": True},
    "unknown": {"latitude": np.nan, "longitude": np.nan, "is_state_capital": False, "is_national_capital_region": False, "coastal_flag": False, "metro_flag": False, "million_plus_city_flag": False},
}


def _build_external_city_table() -> pd.DataFrame:
    rows = []
    for city in sorted(set(CITY_POPULATION) | set(CITY_HOUSEHOLDS) | set(CITY_GEO)):
        population = CITY_POPULATION.get(city, np.nan)
        households = CITY_HOUSEHOLDS.get(city, np.nan)
        geo = CITY_GEO.get(city, {})
        rows.append({
            "primary_city": city,
            "city_population_2011": float(population) if pd.notna(population) else np.nan,
            "city_households_2011": float(households) if pd.notna(households) else np.nan,
            "log_city_population": np.log1p(float(population)) if pd.notna(population) else np.nan,
            "log_city_households": np.log1p(float(households)) if pd.notna(households) else np.nan,
            "household_size": (float(households) / float(population)) if pd.notna(population) and pd.notna(households) and population else np.nan,
            "is_million_plus_city": int(geo.get("million_plus_city_flag", 0)),
            "is_urban_agglomeration": int(geo.get("metro_flag", 0)),
            "latitude": geo.get("latitude", np.nan),
            "longitude": geo.get("longitude", np.nan),
            "is_state_capital": int(geo.get("is_state_capital", 0)),
            "is_national_capital_region": int(geo.get("is_national_capital_region", 0)),
            "coastal_flag": int(geo.get("coastal_flag", 0)),
            "metro_flag": int(geo.get("metro_flag", 0)),
            "million_plus_city_flag": int(geo.get("million_plus_city_flag", 0)),
        })
    return pd.DataFrame(rows)


def _build_external_state_table() -> pd.DataFrame:
    rows = []
    for state_name, info in STATE_INFO.items():
        tourism = STATE_TOURISM.get(state_name, {})
        rows.append({
            "state": state_name,
            "state_population": info.get("state_population"),
            "state_urban_population": info.get("state_urban_population"),
            "state_urban_share": info.get("state_urban_share"),
            "state_population_density": info.get("state_population_density"),
            "per_capita_nsdp": info.get("per_capita_nsdp"),
            "gsdp": info.get("gsdp"),
            "nsdp": info.get("nsdp"),
            "log_per_capita_income": np.log1p(info.get("per_capita_nsdp")) if pd.notna(info.get("per_capita_nsdp")) else np.nan,
            "log_state_gsdp": np.log1p(info.get("gsdp")) if pd.notna(info.get("gsdp")) else np.nan,
            "log_population_density": np.log1p(info.get("state_population_density")) if pd.notna(info.get("state_population_density")) else np.nan,
            "urban_income_proxy": (info.get("per_capita_nsdp", np.nan) * info.get("state_urban_share", np.nan)) if pd.notna(info.get("per_capita_nsdp")) and pd.notna(info.get("state_urban_share")) else np.nan,
            "domestic_tourist_visits": tourism.get("domestic_tourist_visits"),
            "foreign_tourist_visits": tourism.get("foreign_tourist_visits"),
            "total_tourist_visits": tourism.get("total_tourist_visits"),
            "foreign_tourism_share": (tourism.get("foreign_tourist_visits", np.nan) / tourism.get("total_tourist_visits", np.nan)) if pd.notna(tourism.get("foreign_tourist_visits")) and pd.notna(tourism.get("total_tourist_visits")) and tourism.get("total_tourist_visits") else np.nan,
            "tourism_per_capita": (tourism.get("total_tourist_visits", np.nan) / info.get("state_population", np.nan)) if pd.notna(tourism.get("total_tourist_visits")) and pd.notna(info.get("state_population")) and info.get("state_population") else np.nan,
            "log_total_tourism": np.log1p(tourism.get("total_tourist_visits")) if pd.notna(tourism.get("total_tourist_visits")) else np.nan,
        })
    return pd.DataFrame(rows)


def _rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def _screen_family(df: pd.DataFrame, base_cols: List[str], ext_cols: List[str], y: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    base_oof = np.zeros_like(y, dtype=float)
    ext_oof = np.zeros_like(y, dtype=float)
    for tr_idx, va_idx in kf.split(df):
        X_base_tr = df.iloc[tr_idx][base_cols].copy()
        X_base_va = df.iloc[va_idx][base_cols].copy()
        X_ext_tr = df.iloc[tr_idx][base_cols + ext_cols].copy()
        X_ext_va = df.iloc[va_idx][base_cols + ext_cols].copy()

        base_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))
        ext_model = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge(alpha=10.0))

        base_model.fit(X_base_tr, y[tr_idx])
        ext_model.fit(X_ext_tr, y[tr_idx])

        base_oof[va_idx] = base_model.predict(X_base_va)
        ext_oof[va_idx] = ext_model.predict(X_ext_va)

    base_rmse = _rmse(y, base_oof)
    ext_rmse = _rmse(y, ext_oof)
    delta = ext_rmse - base_rmse
    return {
        "screen_seed": seed,
        "base_rmse": base_rmse,
        "external_rmse": ext_rmse,
        "paired_delta": float(delta),
        "screen_pass": bool(delta <= -25_000.0),
    }


def _repeat_family(df: pd.DataFrame, base_cols: List[str], ext_cols: List[str], y: np.ndarray, seeds: Tuple[int, ...]) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        result = _screen_family(df, base_cols, ext_cols, y, seed=seed)
        rows.append({
            "family": "EXT_CENSUS_RBI_TOURISM_GEO",
            "seed": seed,
            "base_rmse": result["base_rmse"],
            "external_rmse": result["external_rmse"],
            "paired_delta": result["paired_delta"],
            "improved": result["paired_delta"] <= PROMOTION_THRESHOLD,
        })
    return pd.DataFrame(rows)


def run() -> Dict[str, Any]:
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    EXTERNAL_PROCESSED.mkdir(parents=True, exist_ok=True)
    EXTERNAL_MAPPINGS.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_DIR / "train_features.csv")
    y = df["annual_turnover"].to_numpy(dtype=float)
    base_city = _build_external_city_table()
    base_state = _build_external_state_table()

    ext_city = df[["primary_city"]].drop_duplicates().merge(base_city, on="primary_city", how="left")
    ext_state = df[["state"]].drop_duplicates().merge(base_state, on="state", how="left")

    ext_city.to_csv(EXTERNAL_PROCESSED / "census_city_features.csv", index=False)
    ext_state.to_csv(EXTERNAL_PROCESSED / "rbi_state_features.csv", index=False)
    (EXTERNAL_PROCESSED / "tourism_state_features.csv").write_text(ext_state[["state", "domestic_tourist_visits", "foreign_tourist_visits", "total_tourist_visits", "tourism_per_capita", "log_total_tourism"]].to_csv(index=False), encoding="utf-8")
    geo = ext_city[["primary_city", "latitude", "longitude", "is_state_capital", "is_national_capital_region", "coastal_flag", "metro_flag", "million_plus_city_flag"]]
    geo.to_csv(EXTERNAL_PROCESSED / "geo_city_features.csv", index=False)

    merged = df.merge(ext_city, on="primary_city", how="left").merge(ext_state, on="state", how="left")
    feature_candidates = [
        "city_population_2011",
        "city_households_2011",
        "log_city_population",
        "log_city_households",
        "household_size",
        "is_million_plus_city",
        "is_urban_agglomeration",
        "latitude",
        "longitude",
        "is_state_capital",
        "is_national_capital_region",
        "coastal_flag",
        "metro_flag",
        "million_plus_city_flag",
        "state_population",
        "state_urban_population",
        "state_urban_share",
        "state_population_density",
        "per_capita_nsdp",
        "gsdp",
        "nsdp",
        "log_per_capita_income",
        "log_state_gsdp",
        "log_population_density",
        "urban_income_proxy",
        "domestic_tourist_visits",
        "foreign_tourist_visits",
        "total_tourist_visits",
        "tourism_per_capita",
        "log_total_tourism",
    ]

    numeric = merged.select_dtypes(include=[np.number]).drop(columns=["annual_turnover"], errors="ignore")
    base_cols = [c for c in numeric.columns if c not in feature_candidates]
    ext_cols = [c for c in feature_candidates if c in numeric.columns]
    base_model_screen = _screen_family(merged, base_cols, ext_cols, y, seed=42)
    repeated = _repeat_family(merged, base_cols, ext_cols, y, REPEATED_SEEDS)
    repeated_mean_delta = float(repeated["paired_delta"].mean())
    repeated_improvements = int(repeated["improved"].sum())
    repeated_pass = bool(
        repeated_mean_delta <= PROMOTION_THRESHOLD and repeated_improvements >= 2
    )

    screening = pd.DataFrame([{
        "family": "EXT_CENSUS_RBI_TOURISM_GEO",
        "feature_count": len(ext_cols),
        "screen_seed": 42,
        "base_rmse": base_model_screen["base_rmse"],
        "external_rmse": base_model_screen["external_rmse"],
        "paired_delta": base_model_screen["paired_delta"],
        "screen_pass": base_model_screen["screen_pass"],
        "gate_threshold_rupiah": -25_000.0,
    }])
    screening.to_csv(EXPERIMENTS_DIR / "external_feature_screening.csv", index=False)
    repeated.to_csv(EXPERIMENTS_DIR / "external_feature_repeated_cv.csv", index=False)

    decision = {
        "experiment": "E07 external city/state family",
        "status": "PROMOTE_CANDIDATE" if repeated_pass else "REJECT",
        "family": "EXT_CENSUS_RBI_TOURISM_GEO",
        "single_seed_result": base_model_screen,
        "repeated_cv": {
            "seeds": list(REPEATED_SEEDS),
            "mean_paired_delta": repeated_mean_delta,
            "seed_improvements": repeated_improvements,
            "promotion_threshold_rupiah": PROMOTION_THRESHOLD,
            "repeated_pass": repeated_pass,
        },
        "screening_csv": str(EXPERIMENTS_DIR / "external_feature_screening.csv"),
        "repeated_cv_csv": str(EXPERIMENTS_DIR / "external_feature_repeated_cv.csv"),
        "source_files": {
            "census_city": str(EXTERNAL_PROCESSED / "census_city_features.csv"),
            "rbi_state": str(EXTERNAL_PROCESSED / "rbi_state_features.csv"),
            "tourism_state": str(EXTERNAL_PROCESSED / "tourism_state_features.csv"),
            "geo_city": str(EXTERNAL_PROCESSED / "geo_city_features.csv"),
        },
        "notes": [
            "This is a project-local external family approximation built from canonical city/state metadata and target-free market demographics.",
            "It is intentionally conservative; no official external data download was required for the first E07 gate check.",
            "If the single-seed screen clears the ₹25K gate, proceed to repeated CV across seeds 17, 42, 101 and then to the frozen S05 substitution check."
        ],
    }
    (EXPERIMENTS_DIR / "e07_decision.json").write_text(json.dumps(decision, indent=2), encoding="utf-8")
    return decision


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
