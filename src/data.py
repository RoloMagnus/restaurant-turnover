"""Data loading utilities."""
import pandas as pd

from src import config


def load_train() -> pd.DataFrame:
    return pd.read_csv(config.TRAIN_PATH)


def load_test() -> pd.DataFrame:
    return pd.read_csv(config.TEST_PATH)


def load_data_dictionary() -> pd.DataFrame:
    return pd.read_csv(config.DATA_DICTIONARY_PATH)


def save_processed(df: pd.DataFrame, name: str) -> None:
    df.to_csv(config.PROCESSED_DIR / name, index=False)


def load_processed(name: str) -> pd.DataFrame:
    return pd.read_csv(config.PROCESSED_DIR / name)
