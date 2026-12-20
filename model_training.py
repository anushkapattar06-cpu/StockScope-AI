"""Time-ordered LSTM forecasting with a held-out test period."""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


@dataclass
class ForecastResult:
    test_dates: pd.DatetimeIndex
    actual: np.ndarray
    predicted: np.ndarray
    future_dates: pd.DatetimeIndex
    future_prices: np.ndarray
    train_size: int


def train_lstm_forecast(
    close: pd.Series,
    lookback: int = 60,
    horizon: int = 30,
    epochs: int = 20,
) -> ForecastResult:
    """Train a univariate LSTM and return held-out predictions and a recursive forecast."""
    prices = pd.to_numeric(close, errors="coerce").dropna().astype("float64")
    if prices.empty or not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any():
        raise ValueError("Closing prices must be finite, positive numbers.")
    if lookback < 5:
        raise ValueError("Lookback must be at least 5 trading days.")
    if horizon < 1:
        raise ValueError("Forecast horizon must be at least 1 trading day.")
    if epochs < 1:
        raise ValueError("Epochs must be at least 1.")

    values = prices.to_numpy().reshape(-1, 1)
    split_at = int(len(values) * 0.8)
    if split_at <= lookback or len(values) - split_at < 2:
        raise ValueError(
            f"Not enough history for a lookback of {lookback} days. "
            "Choose a shorter lookback or a longer date range."
        )

    scaler = MinMaxScaler()
    scaler.fit(values[:split_at])
    scaled = scaler.transform(values)

    train_x, train_y = [], []
    for target_index in range(lookback, split_at):
        train_x.append(scaled[target_index - lookback : target_index])
        train_y.append(scaled[target_index, 0])
    test_x, test_y = [], []
    for target_index in range(split_at, len(scaled)):
        test_x.append(scaled[target_index - lookback : target_index])
        test_y.append(scaled[target_index, 0])

    if not train_x or not test_x:
        raise ValueError("Not enough data to create train and test sequences.")

    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Dense, Dropout, Input, LSTM

    tf.keras.utils.set_random_seed(42)
    model = Sequential(
        [
            Input(shape=(lookback, 1)),
            LSTM(32, return_sequences=True),
            Dropout(0.1),
            LSTM(16),
            Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mean_squared_error")
    callbacks = [
        EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    ]
    validation_split = 0.1 if len(train_x) >= 20 else 0.0
    model.fit(
        np.asarray(train_x, dtype=np.float32),
        np.asarray(train_y, dtype=np.float32),
        epochs=epochs,
        batch_size=min(32, len(train_x)),
        validation_split=validation_split,
        callbacks=callbacks if validation_split else [],
        shuffle=False,
        verbose=0,
    )

    test_predictions = model.predict(
        np.asarray(test_x, dtype=np.float32), verbose=0
    )
    actual_prices = scaler.inverse_transform(np.asarray(test_y).reshape(-1, 1)).ravel()
    predicted_prices = scaler.inverse_transform(test_predictions).ravel()

    rolling_window = scaled[-lookback:].reshape(1, lookback, 1).astype(np.float32)
    future_scaled = []
    for _ in range(horizon):
        next_value = float(model.predict(rolling_window, verbose=0)[0, 0])
        future_scaled.append(next_value)
        rolling_window = np.concatenate(
            [rolling_window[:, 1:, :], np.array([[[next_value]]], dtype=np.float32)],
            axis=1,
        )
    future_prices = scaler.inverse_transform(
        np.asarray(future_scaled).reshape(-1, 1)
    ).ravel()

    dates = pd.DatetimeIndex(prices.index)
    future_dates = pd.bdate_range(dates[-1] + pd.offsets.BDay(1), periods=horizon)
    return ForecastResult(
        test_dates=dates[split_at:],
        actual=actual_prices,
        predicted=predicted_prices,
        future_dates=future_dates,
        future_prices=future_prices,
        train_size=split_at,
    )
