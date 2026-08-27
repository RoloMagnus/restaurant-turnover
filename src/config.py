"""Central configuration: paths, constants, and shared settings."""
from pathlib import Path

# Project root (parent of src/)
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"

ARTIFACTS_DIR = ROOT_DIR / "artifacts"
OOF_DIR = ARTIFACTS_DIR / "oof"
MODELS_DIR = ARTIFACTS_DIR / "models"
FEATURE_IMPORTANCE_DIR = ARTIFACTS_DIR / "feature_importance"
DATA_QUALITY_DIR = ARTIFACTS_DIR / "data_quality"

SUBMISSIONS_DIR = ROOT_DIR / "submissions"
SUBMISSION_DIR = SUBMISSIONS_DIR
EXPERIMENTS_DIR = ROOT_DIR / "experiments"

TRAIN_PATH = RAW_DIR / "train.csv"
TEST_PATH = RAW_DIR / "test.csv"
DATA_DICTIONARY_PATH = RAW_DIR / "data_dictionary.csv"
CITY_CANDIDATE_MATCHES_PATH = DATA_QUALITY_DIR / "city_candidate_matches.csv"
CHECKPOINT1_PATH = PROCESSED_DIR / "checkpoint1.csv"

TARGET = "Annual Turnover"
TARGET_COL = TARGET
ID_COL = "Registration Number"
DROP_COLUMNS = [ID_COL]
DATE_COLUMNS = ["Opening Day of Restaurant"]

COLUMN_NAME_MAP = {
    "Registration Number": "registration_number",
    "Annual Turnover": "annual_turnover",
    "Cuisine": "cuisine",
    "City": "city",
    "Restaurant Location": "restaurant_location",
    "Opening Day of Restaurant": "opening_day_of_restaurant",
    "Facebook Popularity Quotient": "facebook_popularity_quotient",
    "Endorsed By": "endorsed_by",
    "Endoresed By": "endorsed_by",
    "Instagram Popularity Quotient": "instagram_popularity_quotient",
    "Fire Audit": "fire_audit",
    "Liquor License Obtained": "liquor_license_obtained",
    "Situated in a Multi Complex": "situated_in_a_multi_complex",
    "Dedicated Parking": "dedicated_parking",
    "Open Sitting Available": "open_sitting_available",
    "Staff Responsivness": "staff_responsiveness",
    "Comfortablility": "comfortability",
    "Resturant Tier": "restaurant_tier",
    "Restaurant Type": "restaurant_type",
    "Restaurant Theme": "restaurant_theme",
    "Restaurant Zomato Rating": "restaurant_zomato_rating",
    "Restaurant City Tier": "restaurant_city_tier",
    "Order Wait Time": "order_wait_time",
    "Value for Money": "value_for_money",
    "Hygiene Rating": "hygiene_rating",
    "Food Rating": "food_rating",
    "Overall Restaurant Rating": "overall_restaurant_rating",
    "Live Music Rating": "live_music_rating",
    "Comedy Gigs Rating": "comedy_gigs_rating",
    "Value Deals Rating": "value_deals_rating",
    "Live Sports Rating": "live_sports_rating",
    "Ambience": "ambience",
    "Lively": "lively",
    "Service": "service",
    "Privacy": "privacy",
}
ORIGINAL_COLUMN_NAME_MAP = {internal: original for original, internal in COLUMN_NAME_MAP.items()}
ORIGINAL_COLUMN_NAME_MAP["endorsed_by"] = "Endorsed By"
INTERNAL_TARGET = COLUMN_NAME_MAP[TARGET]
INTERNAL_ID_COL = COLUMN_NAME_MAP[ID_COL]
INTERNAL_DATE_COLUMN = COLUMN_NAME_MAP[DATE_COLUMNS[0]]
AGE_REFERENCE_DATE = "2025-01-01"
OPENING_ERA_BOUNDARIES = (2005, 2009, 2012)
OPENING_ERA_CANDIDATES = {
    "suggested": (2005, 2009, 2012),
    "train_year_quartiles": (2008, 2010, 2011),
    "balanced_nearby": (2007, 2009, 2011),
    "broad_periods": (2006, 2009, 2012),
}

RAW_CITY_COLUMN = "City"
INTERNAL_CITY_COLUMN = COLUMN_NAME_MAP[RAW_CITY_COLUMN]
CITY_RAW_FEATURE = "city_raw"
CLEAN_CITY_COLUMN = "city_clean"
PRIMARY_CITY_COLUMN = "primary_city"
STATE_COLUMN = "state"
MISSING_CITY_CODES = {"-1", "unknown", "na", "n/a", ""}
CITY_ALIASES = {
    "banagalore": "bangalore",
    "banaglore": "bangalore",
    "banglore": "bangalore",
    "bengaluru": "bangalore",
    "baroda": "vadodara",
    "bhubaneshwar": "bhubaneswar",
    "bhubneshwar": "bhubaneswar",
    "gajiabaad": "ghaziabad",
    "gandhi nagar": "gandhinagar",
    "gaziabaad": "ghaziabad",
    "guragaon": "gurgaon",
    "gurga": "gurgaon",
    "gurgoan": "gurgaon",
    "hderabad": "hyderabad",
    "hyderabad(bhadurpally)": "hyderabad",
    "indirapuram, ghaziabad": "ghaziabad",
    "kochi/cochin": "kochi",
    "kolkata`": "kolkata",
    "mettur, tamil nadu": "mettur",
    "muzzafarpur": "muzaffarpur",
    "nasikcity": "nashik",
    "new dehli": "new delhi",
    "nouda": "noida",
    "pondi": "pondicherry",
    "pondy": "pondicherry",
    "punchkula": "panchkula",
    "punr": "pune",
    "rayagada, odisha": "rayagada",
    "sadulpur,rajgarh,distt-churu,rajasthan": "sadulpur",
    "shahibabad": "sahibabad",
    "sonepat": "sonipat",
    "technopark, trivandrum": "thiruvananthapuram",
    "tirupathi": "tirupati",
    "trivandrum": "thiruvananthapuram",
    "vizag": "visakhapatnam",
    "vsakhapttnam": "visakhapatnam",
}
CITY_COMPONENTS = {
    "chennai & mumbai": ("chennai", "mumbai"),
    "chennai, bangalore": ("chennai", "bangalore"),
    "kochi/cochin, chennai and coimbatore": ("kochi", "chennai", "coimbatore"),
    "kudankulam ,tarapur": ("kudankulam", "tarapur"),
    "navi mumbai , hyderabad": ("navi mumbai", "hyderabad"),
    "new delhi - jaisalmer": ("new delhi", "jaisalmer"),
}
CITY_STATE_HINTS = {
    "baddi hp": "himachal_pradesh",
    "latur (maharashtra )": "maharashtra",
    "mettur, tamil nadu": "tamil_nadu",
    "rayagada, odisha": "odisha",
    "sadulpur,rajgarh,distt-churu,rajasthan": "rajasthan",
}
CITY_REGION_VALUES = {
    "australia", "bihar", "daman and diu", "delhi/ncr", "haryana",
    "india", "keral", "ncr", "orissa", "rajasthan",
}
CITY_RARE_THRESHOLDS = (1, 2, 5)
CITY_PRIMARY_RARE_THRESHOLD = 5

RANDOM_STATE = 42
N_FOLDS = 5
REPEATED_CV_SEEDS = (17, 42, 101)
TARGET_STRAT_BINS = 10

EXPERIMENT_RESULTS_PATH = EXPERIMENTS_DIR / "results.csv"
PROMOTION_STRONG_DELTA_RMSE = -200_000.0

# Ensure output directories exist
for _dir in (
    PROCESSED_DIR,
    OOF_DIR,
    MODELS_DIR,
    FEATURE_IMPORTANCE_DIR,
    DATA_QUALITY_DIR,
    SUBMISSIONS_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)
