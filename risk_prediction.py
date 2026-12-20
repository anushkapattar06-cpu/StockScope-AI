"""Historical volatility and drawdown-based risk profiling."""

import numpy as np
import pandas as pd


def analyze_risk(close: pd.Series) -> dict[str, float | str]:
    """Estimate near-term volatility risk and summarize historical drawdown."""
    prices = pd.to_numeric(close, errors="coerce").dropna().astype("float64")
    if len(prices) < 3 or not np.isfinite(prices.to_numpy()).all() or (prices <= 0).any():
        raise ValueError("At least three finite, positive closing prices are required.")

    returns = prices.pct_change().dropna()
    annualized_volatility = float(returns.std(ddof=1) * np.sqrt(252))
    recent_returns = returns.tail(20)
    recent_annualized_volatility = float(recent_returns.std(ddof=1) * np.sqrt(252))
    running_peak = prices.cummax()
    drawdowns = prices / running_peak - 1
    maximum_drawdown = float(drawdowns.min())
    if recent_annualized_volatility < 0.20:
        risk_level = "Lower"
    elif recent_annualized_volatility < 0.40:
        risk_level = "Moderate"
    else:
        risk_level = "Higher"

    return {
        "annualized_volatility": annualized_volatility,
        "recent_annualized_volatility": recent_annualized_volatility,
        "maximum_drawdown": maximum_drawdown,
        "risk_level": risk_level,
        "observation_count": int(len(returns)),
        "risk_window_sessions": int(len(recent_returns)),
    }
