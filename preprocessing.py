"""Validation and cleanup for historical OHLCV data."""

import numpy as np
import pandas as pd


def clean_stock_data(data: pd.DataFrame) -> pd.DataFrame:
    """Return sorted, unique, numeric OHLCV rows with invalid prices removed."""
    required = ("Open", "High", "Low", "Close", "Volume")
    if data is None or data.empty:
        raise ValueError("There is no stock data to preprocess.")

    missing = [column for column in required if column not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}.")

    cleaned = data.loc[:, list(required)].copy()
    cleaned.index = pd.to_datetime(cleaned.index, errors="coerce")
    cleaned = cleaned.loc[~cleaned.index.isna()]
    if cleaned.index.tz is not None:
        cleaned.index = cleaned.index.tz_localize(None)
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")].sort_index()

    for column in required:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
    cleaned = cleaned.replace([np.inf, -np.inf], np.nan)
    cleaned = cleaned.dropna(subset=["Open", "High", "Low", "Close"])
    cleaned = cleaned.loc[
        (cleaned["Open"] > 0)
        & (cleaned["High"] > 0)
        & (cleaned["Low"] > 0)
        & (cleaned["Close"] > 0)
    ]
    cleaned["Volume"] = cleaned["Volume"].fillna(0).clip(lower=0)

    if cleaned.empty:
        raise ValueError("No valid market rows remain after data cleaning.")
    cleaned.index.name = "Date"
    return cleaned
