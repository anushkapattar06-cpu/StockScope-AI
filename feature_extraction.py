"""Technical indicators and derived market features."""

import numpy as np
import pandas as pd

from preprocessing import clean_stock_data


def add_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Add common price, momentum, and volatility indicators."""
    features = clean_stock_data(data)
    close = features["Close"]

    features["Daily_Return"] = close.pct_change()
    features["Log_Return"] = np.log(close).diff()
    features["SMA_20"] = close.rolling(window=20, min_periods=20).mean()
    features["SMA_50"] = close.rolling(window=50, min_periods=50).mean()
    features["EMA_20"] = close.ewm(span=20, adjust=False).mean()

    change = close.diff()
    average_gain = change.clip(lower=0).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    average_loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    relative_strength = average_gain / average_loss.replace(0, np.nan)
    features["RSI_14"] = 100 - (100 / (1 + relative_strength))
    features.loc[(average_loss == 0) & (average_gain > 0), "RSI_14"] = 100

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    features["MACD"] = ema_12 - ema_26
    features["MACD_Signal"] = features["MACD"].ewm(span=9, adjust=False).mean()

    rolling_mean = close.rolling(window=20, min_periods=20).mean()
    rolling_std = close.rolling(window=20, min_periods=20).std()
    features["BB_Upper"] = rolling_mean + 2 * rolling_std
    features["BB_Lower"] = rolling_mean - 2 * rolling_std
    features["Volatility_20"] = features["Daily_Return"].rolling(
        window=20, min_periods=20
    ).std() * np.sqrt(252)
    return features
