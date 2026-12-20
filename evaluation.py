"""Forecast performance metrics."""

import numpy as np


def evaluate_forecast(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Calculate MAE, RMSE, MAPE, and R-squared for aligned test predictions."""
    actual_values = np.asarray(actual, dtype=float).ravel()
    predicted_values = np.asarray(predicted, dtype=float).ravel()
    if actual_values.size == 0 or actual_values.shape != predicted_values.shape:
        raise ValueError("Actual and predicted values must be non-empty and aligned.")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("Actual and predicted values must be finite.")
    if np.any(actual_values == 0):
        raise ValueError("MAPE cannot be calculated when actual values include zero.")

    residuals = actual_values - predicted_values
    total_variance = float(np.sum((actual_values - actual_values.mean()) ** 2))
    r_squared = (
        float(1 - np.sum(residuals**2) / total_variance)
        if total_variance > 0
        else float("nan")
    )
    return {
        "mae": float(np.mean(np.abs(residuals))),
        "rmse": float(np.sqrt(np.mean(residuals**2))),
        "mape": float(np.mean(np.abs(residuals / actual_values)) * 100),
        "r2": r_squared,
    }
