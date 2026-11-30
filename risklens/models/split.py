"""Strict time-based train/validation/test splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class TimeSplit:
    """Container for strictly ordered temporal data splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    train_end: str
    val_end: str


def time_based_split(
    df: pd.DataFrame,
    timestamp_col: str = "application_timestamp",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
) -> TimeSplit:
    """Split DataFrame strictly by timestamp without shuffling across time boundaries."""
    if not (0.1 < train_frac < 0.9 and 0.05 <= val_frac < 0.5 and train_frac + val_frac < 0.98):
        raise ValueError("Invalid split fractions.")

    ordered = df.copy()
    ordered["_ts_sort"] = pd.to_datetime(ordered[timestamp_col], utc=True)
    ordered = ordered.sort_values(["_ts_sort", "application_id"]).reset_index(drop=True)

    n = len(ordered)
    i_train = int(n * train_frac)
    i_val = int(n * (train_frac + val_frac))

    train_df = ordered.iloc[:i_train].drop(columns=["_ts_sort"]).reset_index(drop=True)
    val_df = ordered.iloc[i_train:i_val].drop(columns=["_ts_sort"]).reset_index(drop=True)
    test_df = ordered.iloc[i_val:].drop(columns=["_ts_sort"]).reset_index(drop=True)

    train_end = str(train_df[timestamp_col].max())
    val_end = str(val_df[timestamp_col].max())
    return TimeSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        train_end=train_end,
        val_end=val_end,
    )
