"""Cached loading and strict compatibility validation for pretrained models."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data_collection import normalize_ticker

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINED_DIR = PROJECT_ROOT / "trained_models"
TRAINED_TICKER = "RELIANCE.NS"
MAX_IMPLIED_DAILY_MOVE = 0.25


@dataclass(frozen=True)
class PretrainedModelOutput:
    """Validated result or explicit unavailability status for one saved model."""

    model_key: str
    display_name: str
    available: bool
    status: str
    reason: str
    predicted_price: float | None = None
    predicted_change_pct: float | None = None
    predicted_direction: str | None = None
    probabilities: dict[str, float] = field(default_factory=dict)
    top_features: list[tuple[str, float]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PretrainedSuiteResult:
    """Compatibility audit and validated inference outputs across saved models."""

    ticker: str
    trained_ticker: str
    is_ticker_compatible: bool
    latest_close: float | None
    lstm_next_day: PretrainedModelOutput
    rf_next_day: PretrainedModelOutput
    direction_next_day: PretrainedModelOutput
    artifact_inventory: dict[str, str]


@dataclass
class _LoadedPretrainedBundle:
    lstm_model: Any | None
    lstm_scaler: Any | None
    rf_package: dict[str, Any] | None
    rf_leaf_bounds: tuple[float, float] | None
    direction_package: dict[str, Any] | None
    artifact_paths: dict[str, str]
    load_errors: dict[str, str]


def _resolve_artifact_path(filename: str) -> Path | None:
    """Resolve saved model path in trained_models/ first, then project root."""
    candidate = TRAINED_DIR / filename
    if candidate.exists():
        return candidate
    fallback = PROJECT_ROOT / filename
    if fallback.exists():
        return fallback
    return None


@lru_cache(maxsize=1)
def load_pretrained_bundle() -> _LoadedPretrainedBundle:
    """Load and cache all saved model artifacts once per process."""
    paths: dict[str, str] = {}
    errors: dict[str, str] = {}

    lstm_path = _resolve_artifact_path("lstm_model.keras")
    scaler_path = _resolve_artifact_path("lstm_scaler.pkl")
    rf_path = _resolve_artifact_path("random_forest_improved.pkl")
    direction_path = _resolve_artifact_path("direction_model.pkl")

    lstm_model = None
    lstm_scaler = None
    rf_package = None
    rf_leaf_bounds = None
    direction_package = None

    if lstm_path:
        paths["lstm_model"] = str(lstm_path)
        try:
            from tensorflow.keras.models import load_model

            lstm_model = load_model(lstm_path)
        except Exception as exc:
            errors["lstm_model"] = f"Failed to load LSTM model: {exc}"
    else:
        errors["lstm_model"] = "lstm_model.keras not found."

    if scaler_path:
        paths["lstm_scaler"] = str(scaler_path)
        try:
            lstm_scaler = joblib.load(scaler_path)
        except Exception as exc:
            errors["lstm_scaler"] = f"Failed to load LSTM scaler: {exc}"
    else:
        errors["lstm_scaler"] = "lstm_scaler.pkl not found."

    if rf_path:
        paths["random_forest"] = str(rf_path)
        try:
            loaded_rf = joblib.load(rf_path)
            rf_package = loaded_rf
            estimators = getattr(loaded_rf.get("model"), "estimators_", ())
            if estimators:
                leaves = np.concatenate([est.tree_.value.ravel() for est in estimators])
                rf_leaf_bounds = (float(np.min(leaves)), float(np.max(leaves)))
        except Exception as exc:
            errors["random_forest"] = f"Failed to load Random Forest regressor: {exc}"
    else:
        errors["random_forest"] = "random_forest_improved.pkl not found."

    if direction_path:
        paths["direction_model"] = str(direction_path)
        try:
            direction_package = joblib.load(direction_path)
        except Exception as exc:
            errors["direction_model"] = f"Failed to load direction classifier: {exc}"
    else:
        errors["direction_model"] = "direction_model.pkl not found."

    return _LoadedPretrainedBundle(
        lstm_model=lstm_model,
        lstm_scaler=lstm_scaler,
        rf_package=rf_package,
        rf_leaf_bounds=rf_leaf_bounds,
        direction_package=direction_package,
        artifact_paths=paths,
        load_errors=errors,
    )


def build_pretrained_rf_features(data: pd.DataFrame) -> pd.DataFrame:
    """Construct the exact 20 features expected by the saved RF & direction pickles."""
    df = data.copy()
    close = pd.to_numeric(df["Close"], errors="coerce")

    df["Return_1"] = close.pct_change()
    df["MA_5"] = close.rolling(5).mean()
    df["MA_10"] = close.rolling(10).mean()
    df["MA_20"] = close.rolling(20).mean()
    df["MA_50"] = close.rolling(50).mean()

    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(14).mean()
    avg_loss = loss.rolling(14).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["RSI"] = 100 - (100 / (1 + rs))
    df.loc[(avg_loss == 0) & (avg_gain > 0), "RSI"] = 100.0

    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema_12 - ema_26
    df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

    df["Price_Range"] = pd.to_numeric(df["High"], errors="coerce") - pd.to_numeric(
        df["Low"], errors="coerce"
    )
    df["Volume_Change"] = pd.to_numeric(df["Volume"], errors="coerce").pct_change()

    for lag in range(1, 6):
        df[f"Close_Lag_{lag}"] = close.shift(lag)

    return df.replace([np.inf, -np.inf], np.nan)


def _top_importances(model: Any, feature_names: list[str], top_k: int = 5) -> list[tuple[str, float]]:
    importances = getattr(model, "feature_importances_", None)
    if importances is None or len(importances) != len(feature_names):
        return []
    pairs = [(str(name), float(val)) for name, val in zip(feature_names, importances)]
    pairs.sort(key=lambda item: item[1], reverse=True)
    return pairs[:top_k]


def _unavailable_ticker_message(symbol: str, domain_hint: str) -> str:
    return (
        f"Unavailable for {symbol}: this pretrained model was trained exclusively on "
        f"{TRAINED_TICKER} ({domain_hint}). Applying it to other stocks would produce "
        "out-of-distribution predictions."
    )


def _validate_lstm_pretrained(
    symbol: str,
    stock_data: pd.DataFrame,
    latest_close: float,
    bundle: _LoadedPretrainedBundle,
) -> PretrainedModelOutput:
    if bundle.lstm_model is None or bundle.lstm_scaler is None:
        reason = bundle.load_errors.get("lstm_model") or bundle.load_errors.get(
            "lstm_scaler", "Pretrained LSTM artifact missing."
        )
        return PretrainedModelOutput(
            model_key="lstm_next_day",
            display_name="Pretrained LSTM (Next-Day Close)",
            available=False,
            status="unavailable_missing",
            reason=reason,
        )

    scaler = bundle.lstm_scaler
    scale_min = float(scaler.data_min_[0])
    scale_max = float(scaler.data_max_[0])
    domain_hint = f"price scaler range ₹{scale_min:,.2f}–₹{scale_max:,.2f}"

    if symbol != TRAINED_TICKER:
        return PretrainedModelOutput(
            model_key="lstm_next_day",
            display_name="Pretrained LSTM (Next-Day Close)",
            available=False,
            status="unavailable_ticker",
            reason=_unavailable_ticker_message(symbol, domain_hint),
            metadata={"trained_ticker": TRAINED_TICKER, "scaler_min": scale_min, "scaler_max": scale_max},
        )

    close_prices = pd.to_numeric(stock_data["Close"], errors="coerce").dropna()
    if len(close_prices) < 60:
        return PretrainedModelOutput(
            model_key="lstm_next_day",
            display_name="Pretrained LSTM (Next-Day Close)",
            available=False,
            status="unavailable_history",
            reason=f"Requires at least 60 valid closing sessions (received {len(close_prices)}).",
        )

    last_60 = close_prices.iloc[-60:].to_numpy(dtype=float).reshape(-1, 1)
    recent_median = float(np.median(last_60))
    if recent_median < scale_min * 0.65 or recent_median > scale_max * 1.35:
        return PretrainedModelOutput(
            model_key="lstm_next_day",
            display_name="Pretrained LSTM (Next-Day Close)",
            available=False,
            status="unavailable_domain",
            reason=(
                f"Recent {symbol} median close (₹{recent_median:,.2f}) is outside the "
                f"calibrated scaler domain (₹{scale_min:,.2f}–₹{scale_max:,.2f})."
            ),
            metadata={"trained_ticker": TRAINED_TICKER, "scaler_min": scale_min, "scaler_max": scale_max},
        )

    try:
        scaled_seq = scaler.transform(last_60).reshape(1, 60, 1)
        scaled_pred = bundle.lstm_model.predict(scaled_seq, verbose=0)
        pred_price = float(scaler.inverse_transform(scaled_pred)[0][0])
    except Exception as exc:
        return PretrainedModelOutput(
            model_key="lstm_next_day",
            display_name="Pretrained LSTM (Next-Day Close)",
            available=False,
            status="unavailable_error",
            reason=f"Pretrained LSTM inference failed: {exc}",
        )

    if not np.isfinite(pred_price) or pred_price <= 0:
        return PretrainedModelOutput(
            model_key="lstm_next_day",
            display_name="Pretrained LSTM (Next-Day Close)",
            available=False,
            status="unavailable_domain",
            reason="Pretrained LSTM produced a non-finite or non-positive value.",
        )

    implied_move = (pred_price / latest_close) - 1.0
    if abs(implied_move) > MAX_IMPLIED_DAILY_MOVE:
        return PretrainedModelOutput(
            model_key="lstm_next_day",
            display_name="Pretrained LSTM (Next-Day Close)",
            available=False,
            status="unavailable_domain",
            reason=(
                f"Pretrained LSTM output (₹{pred_price:,.2f}, {implied_move:+.1%}) failed "
                "single-session sanity bounds (±25%)."
            ),
        )

    domain_note = (
        "Validated on RELIANCE.NS historical close sequence."
        if scale_min <= latest_close <= scale_max
        else (
            f"Validated on RELIANCE.NS (note: latest close ₹{latest_close:,.2f} sits slightly "
            f"outside training scaler ₹{scale_min:,.2f}–₹{scale_max:,.2f})."
        )
    )
    return PretrainedModelOutput(
        model_key="lstm_next_day",
        display_name="Pretrained LSTM (Next-Day Close)",
        available=True,
        status="validated",
        reason=domain_note,
        predicted_price=pred_price,
        predicted_change_pct=implied_move * 100.0,
        metadata={
            "trained_ticker": TRAINED_TICKER,
            "scaler_min": scale_min,
            "scaler_max": scale_max,
            "lookback": 60,
        },
    )


def _validate_rf_pretrained(
    symbol: str,
    feature_df: pd.DataFrame,
    latest_close: float,
    bundle: _LoadedPretrainedBundle,
) -> PretrainedModelOutput:
    if bundle.rf_package is None:
        return PretrainedModelOutput(
            model_key="rf_next_day",
            display_name="Pretrained Random Forest (Next-Day Close)",
            available=False,
            status="unavailable_missing",
            reason=bundle.load_errors.get("random_forest", "random_forest_improved.pkl missing."),
        )

    rf_model = bundle.rf_package["model"]
    features = list(bundle.rf_package["features"])
    leaf_min, leaf_max = bundle.rf_leaf_bounds or (850.0, 1600.0)
    domain_hint = f"tree leaf bounds ₹{leaf_min:,.2f}–₹{leaf_max:,.2f}"

    if symbol != TRAINED_TICKER:
        return PretrainedModelOutput(
            model_key="rf_next_day",
            display_name="Pretrained Random Forest (Next-Day Close)",
            available=False,
            status="unavailable_ticker",
            reason=_unavailable_ticker_message(symbol, domain_hint),
            metadata={"trained_ticker": TRAINED_TICKER, "leaf_min": leaf_min, "leaf_max": leaf_max},
        )

    valid_rows = feature_df.dropna(subset=features)
    if valid_rows.empty:
        return PretrainedModelOutput(
            model_key="rf_next_day",
            display_name="Pretrained Random Forest (Next-Day Close)",
            available=False,
            status="unavailable_history",
            reason="Not enough historical sessions to compute 50-day MA and lag features.",
        )

    if latest_close < leaf_min * 0.90 or latest_close > leaf_max * 1.10:
        return PretrainedModelOutput(
            model_key="rf_next_day",
            display_name="Pretrained Random Forest (Next-Day Close)",
            available=False,
            status="unavailable_domain",
            reason=(
                f"Latest close (₹{latest_close:,.2f}) lies outside Random Forest leaf bounds "
                f"(₹{leaf_min:,.2f}–₹{leaf_max:,.2f}); tree regressors cannot extrapolate."
            ),
            metadata={"trained_ticker": TRAINED_TICKER, "leaf_min": leaf_min, "leaf_max": leaf_max},
        )

    try:
        latest_row = valid_rows.iloc[[-1]][features]
        pred_price = float(rf_model.predict(latest_row)[0])
    except Exception as exc:
        return PretrainedModelOutput(
            model_key="rf_next_day",
            display_name="Pretrained Random Forest (Next-Day Close)",
            available=False,
            status="unavailable_error",
            reason=f"Pretrained Random Forest inference failed: {exc}",
        )

    if not np.isfinite(pred_price) or pred_price <= 0:
        return PretrainedModelOutput(
            model_key="rf_next_day",
            display_name="Pretrained Random Forest (Next-Day Close)",
            available=False,
            status="unavailable_domain",
            reason="Random Forest produced a non-finite or non-positive prediction.",
        )

    implied_move = (pred_price / latest_close) - 1.0
    if abs(implied_move) > MAX_IMPLIED_DAILY_MOVE:
        return PretrainedModelOutput(
            model_key="rf_next_day",
            display_name="Pretrained Random Forest (Next-Day Close)",
            available=False,
            status="unavailable_domain",
            reason=(
                f"Random Forest output (₹{pred_price:,.2f}, {implied_move:+.1%}) failed "
                "single-session sanity bounds (±25%)."
            ),
        )

    return PretrainedModelOutput(
        model_key="rf_next_day",
        display_name="Pretrained Random Forest (Next-Day Close)",
        available=True,
        status="validated",
        reason="Validated against RELIANCE.NS feature schema and leaf domain.",
        predicted_price=pred_price,
        predicted_change_pct=implied_move * 100.0,
        top_features=_top_importances(rf_model, features),
        metadata={
            "trained_ticker": TRAINED_TICKER,
            "leaf_min": leaf_min,
            "leaf_max": leaf_max,
            "n_estimators": getattr(rf_model, "n_estimators", None),
        },
    )


def _validate_direction_pretrained(
    symbol: str,
    feature_df: pd.DataFrame,
    latest_close: float,
    bundle: _LoadedPretrainedBundle,
) -> PretrainedModelOutput:
    if bundle.direction_package is None:
        return PretrainedModelOutput(
            model_key="direction_next_day",
            display_name="Pretrained Direction Classifier",
            available=False,
            status="unavailable_missing",
            reason=bundle.load_errors.get("direction_model", "direction_model.pkl missing."),
        )

    dir_model = bundle.direction_package["model"]
    features = list(bundle.direction_package["features"])
    leaf_min, leaf_max = bundle.rf_leaf_bounds or (850.0, 1600.0)
    domain_hint = "raw RELIANCE.NS price, volume & technical features"

    if symbol != TRAINED_TICKER:
        return PretrainedModelOutput(
            model_key="direction_next_day",
            display_name="Pretrained Direction Classifier",
            available=False,
            status="unavailable_ticker",
            reason=_unavailable_ticker_message(symbol, domain_hint),
            metadata={"trained_ticker": TRAINED_TICKER},
        )

    valid_rows = feature_df.dropna(subset=features)
    if valid_rows.empty:
        return PretrainedModelOutput(
            model_key="direction_next_day",
            display_name="Pretrained Direction Classifier",
            available=False,
            status="unavailable_history",
            reason="Not enough historical sessions to compute direction model features.",
        )

    if latest_close < leaf_min * 0.65 or latest_close > leaf_max * 1.35:
        return PretrainedModelOutput(
            model_key="direction_next_day",
            display_name="Pretrained Direction Classifier",
            available=False,
            status="unavailable_domain",
            reason=(
                f"Latest close (₹{latest_close:,.2f}) is outside the RELIANCE.NS "
                "training price domain used for unscaled price features."
            ),
        )

    try:
        latest_row = valid_rows.iloc[[-1]][features]
        pred_class = int(dir_model.predict(latest_row)[0])
        probs_arr = dir_model.predict_proba(latest_row)[0]
        classes = list(getattr(dir_model, "classes_", [0, 1]))
        prob_map = {
            ("UP" if int(cls) == 1 else "DOWN"): float(prob)
            for cls, prob in zip(classes, probs_arr)
        }
    except Exception as exc:
        return PretrainedModelOutput(
            model_key="direction_next_day",
            display_name="Pretrained Direction Classifier",
            available=False,
            status="unavailable_error",
            reason=f"Direction classifier inference failed: {exc}",
        )

    direction_label = "UP" if pred_class == 1 else "DOWN"
    return PretrainedModelOutput(
        model_key="direction_next_day",
        display_name="Pretrained Direction Classifier",
        available=True,
        status="validated",
        reason="Validated on RELIANCE.NS 20-feature technical & volume snapshot.",
        predicted_direction=direction_label,
        probabilities=prob_map,
        top_features=_top_importances(dir_model, features),
        metadata={
            "trained_ticker": TRAINED_TICKER,
            "n_estimators": getattr(dir_model, "n_estimators", None),
        },
    )


def evaluate_pretrained_models(ticker: str, stock_data: pd.DataFrame) -> PretrainedSuiteResult:
    """Validate compatibility and run pretrained saved models when suitable."""
    symbol = normalize_ticker(ticker)
    bundle = load_pretrained_bundle()

    if stock_data is None or stock_data.empty:
        empty_msg = "No market rows available for inference."
        return PretrainedSuiteResult(
            ticker=symbol,
            trained_ticker=TRAINED_TICKER,
            is_ticker_compatible=symbol == TRAINED_TICKER,
            latest_close=None,
            lstm_next_day=PretrainedModelOutput(
                "lstm_next_day", "Pretrained LSTM (Next-Day Close)", False, "unavailable_history", empty_msg
            ),
            rf_next_day=PretrainedModelOutput(
                "rf_next_day", "Pretrained Random Forest (Next-Day Close)", False, "unavailable_history", empty_msg
            ),
            direction_next_day=PretrainedModelOutput(
                "direction_next_day", "Pretrained Direction Classifier", False, "unavailable_history", empty_msg
            ),
            artifact_inventory=bundle.artifact_paths,
        )

    latest_close = float(pd.to_numeric(stock_data["Close"], errors="coerce").dropna().iloc[-1])
    rf_features = build_pretrained_rf_features(stock_data)

    return PretrainedSuiteResult(
        ticker=symbol,
        trained_ticker=TRAINED_TICKER,
        is_ticker_compatible=(symbol == TRAINED_TICKER),
        latest_close=latest_close,
        lstm_next_day=_validate_lstm_pretrained(symbol, stock_data, latest_close, bundle),
        rf_next_day=_validate_rf_pretrained(symbol, rf_features, latest_close, bundle),
        direction_next_day=_validate_direction_pretrained(symbol, rf_features, latest_close, bundle),
        artifact_inventory=bundle.artifact_paths,
    )
