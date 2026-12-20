
"""Explainable AI for stock recommendations."""

import numpy as np
import pandas as pd


def generate_recommendation(
    latest_price,
    lstm_price,
    rf_price,
    direction,
    risk,
    rsi=None,
    macd=None,
    macd_signal=None,
):
    reasons = []
    score = 0

    lstm_change = (lstm_price / latest_price - 1) * 100
    rf_change = (rf_price / latest_price - 1) * 100

    # LSTM prediction
    if lstm_change > 1:
        score += 1
        reasons.append("LSTM forecasts an upward price movement.")
    elif lstm_change < -1:
        score -= 1
        reasons.append("LSTM forecasts a downward price movement.")
    else:
        reasons.append("LSTM forecasts relatively stable prices.")

    # Random Forest prediction
    if rf_change > 1:
        score += 1
        reasons.append("Random Forest predicts a higher price.")
    elif rf_change < -1:
        score -= 1
        reasons.append("Random Forest predicts a lower price.")
    else:
        reasons.append("Random Forest predicts a relatively stable price.")

    # Direction prediction
    direction = str(direction).upper()

    if direction == "UP":
        score += 1
        reasons.append("Direction classifier predicts UP.")
    elif direction == "DOWN":
        score -= 1
        reasons.append("Direction classifier predicts DOWN.")

    # Technical indicators
    if rsi is not None:
        if rsi < 30:
            score += 1
            reasons.append("RSI indicates potentially oversold conditions.")
        elif rsi > 70:
            score -= 1
            reasons.append("RSI indicates potentially overbought conditions.")
        else:
            reasons.append("RSI is in a neutral range.")

    if macd is not None and macd_signal is not None:
        if macd > macd_signal:
            score += 1
            reasons.append("MACD is above its signal line.")
        else:
            score -= 1
            reasons.append("MACD is below its signal line.")

    # Risk adjustment
    risk = str(risk).upper()

    if risk == "HIGH":
        reasons.append("High predicted risk: recommendation downgraded to HOLD.")
        recommendation = "HOLD"
    elif score >= 2:
        recommendation = "BUY"
    elif score <= -2:
        recommendation = "SELL"
    else:
        recommendation = "HOLD"

    return {
        "recommendation": recommendation,
        "score": score,
        "lstm_change_pct": lstm_change,
        "rf_change_pct": rf_change,
        "reasons": reasons,
        "explanation": " ".join(reasons),
        "risk": risk,
    }
def explain_forecast(close, forecast, recent_window=20):
    """Provide plain-language context for an LSTM forecast."""

    prices = pd.to_numeric(close, errors="coerce").dropna().astype("float64")
    future = np.asarray(forecast, dtype=float).ravel()

    if prices.empty or future.size == 0:
        raise ValueError("Not enough price data to explain the forecast.")

    latest = float(prices.iloc[-1])
    final_forecast = float(future[-1])

    change_pct = (final_forecast / latest - 1) * 100

    recent = prices.tail(recent_window)
    recent_return = float(
        (recent.iloc[-1] / recent.iloc[0] - 1) * 100
    ) if len(recent) > 1 else 0.0

    daily_volatility = float(
        recent.pct_change().dropna().std(ddof=1) * np.sqrt(252) * 100
    ) if len(recent) > 1 else 0.0

    if change_pct > 0.5:
        direction = "higher"
    elif change_pct < -0.5:
        direction = "lower"
    else:
        direction = "near the latest close"

    summary = (
        f"The LSTM forecast ends {change_pct:.2f}% {direction} "
        f"than the latest closing price. "
        f"The recent {len(recent)}-session return was "
        f"{recent_return:.2f}%, with annualized volatility of "
        f"{daily_volatility:.2f}%."
    )

    return {
        "direction": direction,
        "forecast_change_pct": change_pct,
        "recent_return_pct": recent_return,
        "recent_annualized_volatility_pct": daily_volatility,
        "summary": summary,
    }