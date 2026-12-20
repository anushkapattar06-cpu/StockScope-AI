
import joblib
import pandas as pd
import numpy as np
from pathlib import Path

MODEL_PATH = Path("trained_models/random_forest_improved.pkl")


def predict_next_day(data):
    # Load trained Random Forest model
    saved_data = joblib.load(MODEL_PATH)

    model = saved_data["model"]
    features = saved_data["features"]

    df = data.copy()

    # Calculate technical indicators
    df["Return_1"] = df["Close"].pct_change()

    df["MA_5"] = df["Close"].rolling(5).mean()
    df["MA_10"] = df["Close"].rolling(10).mean()
    df["MA_20"] = df["Close"].rolling(20).mean()
    df["MA_50"] = df["Close"].rolling(50).mean()

    delta = df["Close"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)

    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()

    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))

    ema_12 = df["Close"].ewm(span=12, adjust=False).mean()
    ema_26 = df["Close"].ewm(span=26, adjust=False).mean()

    df["MACD"] = ema_12 - ema_26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df["Price_Range"] = df["High"] - df["Low"]
    df["Volume_Change"] = df["Volume"].pct_change()

    for i in range(1, 6):
        df[f"Close_Lag_{i}"] = df["Close"].shift(i)

    df = df.replace([np.inf, -np.inf], np.nan)
    latest = df.dropna(subset=features).iloc[[-1]]

    prediction = model.predict(latest[features])[0]

    return float(prediction)

from tensorflow.keras.models import load_model

LSTM_MODEL_PATH = Path("trained_models/lstm_model.keras")
LSTM_SCALER_PATH = Path("trained_models/lstm_scaler.pkl")

def predict_lstm_next_day(data):
    # Load saved LSTM model and scaler
    lstm_model = load_model(LSTM_MODEL_PATH)
    scaler = joblib.load(LSTM_SCALER_PATH)

    # Get latest 60 closing prices
    close_prices = pd.to_numeric(
        data["Close"], errors="coerce"
    ).dropna()

    if len(close_prices) < 60:
        raise ValueError("At least 60 closing prices are required.")

    last_60 = close_prices.iloc[-60:].values.reshape(-1, 1)

    # Scale prices using the original training scaler
    scaled_data = scaler.transform(last_60)

    # Reshape for LSTM input: (samples, 60 days, 1 feature)
    input_data = scaled_data.reshape(1, 60, 1)

    # Predict next day's scaled closing price
    scaled_prediction = lstm_model.predict(input_data, verbose=0)

    # Convert prediction back to actual price
    prediction = scaler.inverse_transform(
        scaled_prediction
    )[0][0]

    return float(prediction)
