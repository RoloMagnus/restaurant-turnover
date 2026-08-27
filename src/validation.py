"""Cross-validation splitting strategies."""
from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, StratifiedKFold

from src import config


def get_kfold(n_splits: int = config.N_FOLDS, random_state: int = config.RANDOM_STATE) -> KFold:
    return KFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def make_target_bins(
    y: Sequence[float],
    q: int = 10,
) -> pd.Series:
    """Create quantile bins for stratified regression splits.

    Bins are used only for fold assignment; the raw target remains unchanged
    for fitting and evaluation.
    """
    y_series = pd.Series(np.asarray(y), copy=False)
    bins = pd.qcut(y_series, q=q, labels=False, duplicates="drop")
    return bins.astype(int)


def get_target_stratified_kfold(
    n_splits: int = config.N_FOLDS,
    random_state: int = config.RANDOM_STATE,
) -> StratifiedKFold:
    """Return a StratifiedKFold for regression using externally created bins."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)


def get_target_stratified_splits(
    X: pd.DataFrame | np.ndarray,
    y: Sequence[float],
    n_splits: int = config.N_FOLDS,
    random_state: int = config.RANDOM_STATE,
    q: int = 10,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], pd.Series]:
    """Generate target-stratified CV splits for regression problems.

    Returns both fold indices and the quantile bins used for stratification.
    """
    y_bins = make_target_bins(y, q=q)
    skf = get_target_stratified_kfold(n_splits=n_splits, random_state=random_state)
    splits = list(skf.split(X, y_bins))
    return splits, y_bins


def summarize_stratified_splits(
    splits: Iterable[Tuple[np.ndarray, np.ndarray]],
    y_bins: Sequence[int],
) -> pd.DataFrame:
    """Summarize per-fold train/valid sizes and bin coverage diagnostics."""
    y_bins_series = pd.Series(np.asarray(y_bins), copy=False)
    rows = []
    for fold, (tr_idx, va_idx) in enumerate(splits, start=1):
        train_bins = y_bins_series.iloc[tr_idx]
        valid_bins = y_bins_series.iloc[va_idx]
        rows.append(
            {
                "fold": fold,
                "train_size": int(len(tr_idx)),
                "valid_size": int(len(va_idx)),
                "train_unique_bins": int(train_bins.nunique()),
                "valid_unique_bins": int(valid_bins.nunique()),
                "train_bin_min_count": int(train_bins.value_counts().min()),
                "valid_bin_min_count": int(valid_bins.value_counts().min()),
            }
        )
    return pd.DataFrame(rows)


def get_repeated_target_stratified_splits(
    X: pd.DataFrame | np.ndarray,
    y: Sequence[float],
    seeds: Sequence[int] = config.REPEATED_CV_SEEDS,
    n_splits: int = config.N_FOLDS,
    q: int = config.TARGET_STRAT_BINS,
) -> list[dict]:
    """Create repeated target-stratified CV definitions across multiple seeds.

    Returns a list of dictionaries with `seed`, `splits`, and `y_bins`.
    """
    repeated = []
    for seed in seeds:
        splits, y_bins = get_target_stratified_splits(
            X=X,
            y=y,
            n_splits=n_splits,
            random_state=seed,
            q=q,
        )
        repeated.append({"seed": int(seed), "splits": splits, "y_bins": y_bins})
    return repeated
