"""Cached data retrieval and progressive AI/ML analysis pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd
import streamlit as st

from data_collection import fetch_stock_data, normalize_ticker
from evaluation import evaluate_forecast
from explainability import explain_forecast, generate_recommendation
from feature_extraction import add_technical_indicators
from model_training import ForecastResult, train_lstm_forecast
from preprocessing import clean_stock_data
from risk_model import RiskModelResult, train_random_forest_risk
from risk_prediction import analyze_risk
from services.companies import CompanyProfile, currency_for_symbol, get_company_profile
from services.model_compatibility import PretrainedSuiteResult, evaluate_pretrained_models

TIMEFRAME_OPTIONS: tuple[str, ...] = ("1W", "1M", "3M", "6M", "1Y", "ALL")

_TIMEFRAME_DAYS: dict[str, int] = {
    "1W": 7,
    "1M": 30,
    "3M": 91,
    "6M": 182,
    "1Y": 365,
}


@dataclass(frozen=True)
class QuoteSnapshot:
    """Latest session quote and period bounds for a ticker."""

    symbol: str
    company_name: str
    currency: str
    as_of_date: date
    latest_close: float
    previous_close: float
    day_change: float
    day_change_pct: float
    open_price: float
    day_high: float
    day_low: float
    volume: float
    period_high: float
    period_low: float
    session_count: int


@dataclass(frozen=True)
class BaseMarketStage:
    """Stage 1 output: OHLCV, indicators, statistical risk, and pretrained model checks."""

    profile: CompanyProfile
    stock_data: pd.DataFrame
    features: pd.DataFrame
    quote: QuoteSnapshot
    statistical_risk: dict[str, float | str] | None
    statistical_risk_error: str | None
    pretrained: PretrainedSuiteResult


@dataclass(frozen=True)
class TickerLSTMAnalysis:
    """Stage 2 output: per-ticker time-ordered LSTM forecast and held-out evaluation."""

    available: bool
    reason: str
    result: ForecastResult | None = None
    metrics: dict[str, float] | None = None
    explanation: dict[str, Any] | None = None


@dataclass(frozen=True)
class TickerRFRiskAnalysis:
    """Stage 3 output: per-ticker walk-forward Random Forest volatility classification."""

    available: bool
    reason: str
    result: RiskModelResult | None = None


@dataclass(frozen=True)
class DecisionSupportSummary:
    """Validated Buy/Sell/Hold decision support or transparent partial technical context."""

    signal_available: bool
    recommendation: str | None
    score: int | None
    explanation: str
    reasons: tuple[str, ...]
    technical_observations: tuple[str, ...]


@st.cache_data(ttl=3600, show_spinner=False)
def load_cached_market_data(ticker: str, start_date: date, end_date: date) -> pd.DataFrame:
    """Fetch and clean historical OHLCV once per (ticker, start_date, end_date)."""
    symbol = normalize_ticker(ticker)
    raw = fetch_stock_data(symbol, start_date, end_date)
    return clean_stock_data(raw)


def slice_timeframe(data: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """Filter an already-downloaded OHLCV or feature frame to a display timeframe."""
    if data is None or data.empty or timeframe == "ALL":
        return data
    days = _TIMEFRAME_DAYS.get(timeframe)
    if days is None:
        return data
    end_ts = pd.Timestamp(data.index.max())
    start_ts = end_ts - pd.Timedelta(days=days)
    sliced = data.loc[data.index >= start_ts]
    if timeframe == "1W" and len(sliced) < min(5, len(data)):
        return data.tail(min(5, len(data)))
    return sliced if not sliced.empty else data


def compute_quote_snapshot(
    symbol: str,
    stock_data: pd.DataFrame,
    profile: CompanyProfile | None = None,
) -> QuoteSnapshot:
    """Extract latest quote metrics from cleaned OHLCV history."""
    resolved_profile = profile or get_company_profile(symbol)
    latest_row = stock_data.iloc[-1]
    latest_close = float(latest_row["Close"])
    previous_close = (
        float(stock_data["Close"].iloc[-2]) if len(stock_data) > 1 else latest_close
    )
    day_change = latest_close - previous_close
    day_change_pct = (day_change / previous_close * 100.0) if previous_close else 0.0

    return QuoteSnapshot(
        symbol=resolved_profile.symbol,
        company_name=resolved_profile.name,
        currency=currency_for_symbol(resolved_profile.symbol),
        as_of_date=pd.Timestamp(stock_data.index[-1]).date(),
        latest_close=latest_close,
        previous_close=previous_close,
        day_change=day_change,
        day_change_pct=day_change_pct,
        open_price=float(latest_row["Open"]),
        day_high=float(latest_row["High"]),
        day_low=float(latest_row["Low"]),
        volume=float(latest_row["Volume"]),
        period_high=float(stock_data["High"].max()),
        period_low=float(stock_data["Low"].min()),
        session_count=int(len(stock_data)),
    )


def _series_signature(ticker: str, frame: pd.DataFrame) -> tuple[str, str, str, int, float]:
    return (
        ticker,
        str(pd.Timestamp(frame.index[0]).date()),
        str(pd.Timestamp(frame.index[-1]).date()),
        int(len(frame)),
        round(float(frame["Close"].iloc[-1]), 6),
    )


def load_base_market_stage(
    ticker: str,
    start_date: date | None = None,
    end_date: date | None = None,
) -> BaseMarketStage:
    """Load cached market data, indicators, statistical risk, and pretrained gates."""
    resolved_end = end_date or date.today()
    resolved_start = start_date or (resolved_end - timedelta(days=5 * 365))
    profile = get_company_profile(ticker)

    stock_data = load_cached_market_data(profile.symbol, resolved_start, resolved_end)
    features = add_technical_indicators(stock_data)
    quote = compute_quote_snapshot(profile.symbol, stock_data, profile=profile)

    try:
        stat_risk = analyze_risk(stock_data["Close"])
        stat_risk_err = None
    except ValueError as exc:
        stat_risk = None
        stat_risk_err = str(exc)

    pretrained = evaluate_pretrained_models(profile.symbol, stock_data)
    return BaseMarketStage(
        profile=profile,
        stock_data=stock_data,
        features=features,
        quote=quote,
        statistical_risk=stat_risk,
        statistical_risk_error=stat_risk_err,
        pretrained=pretrained,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_ticker_lstm(
    signature: tuple[str, str, str, int, float],
    _close: pd.Series,
    lookback: int,
    horizon: int,
    epochs: int,
) -> TickerLSTMAnalysis:
    del signature
    try:
        result = train_lstm_forecast(
            _close,
            lookback=lookback,
            horizon=horizon,
            epochs=epochs,
        )
        metrics = evaluate_forecast(result.actual, result.predicted)
        explanation = explain_forecast(_close, result.future_prices)
        return TickerLSTMAnalysis(
            available=True,
            reason=(
                f"Trained on {result.train_size:,} sessions and evaluated on "
                f"{len(result.actual):,} held-out sessions."
            ),
            result=result,
            metrics=metrics,
            explanation=explanation,
        )
    except (ValueError, RuntimeError) as exc:
        return TickerLSTMAnalysis(available=False, reason=str(exc))
    except Exception as exc:
        return TickerLSTMAnalysis(available=False, reason=f"LSTM analysis unavailable: {exc}")


def run_ticker_lstm_stage(
    ticker: str,
    stock_data: pd.DataFrame,
    lookback: int = 60,
    horizon: int = 30,
    epochs: int = 15,
) -> TickerLSTMAnalysis:
    """Run or retrieve cached per-ticker LSTM forecast and evaluation."""
    signature = _series_signature(normalize_ticker(ticker), stock_data)
    return _cached_ticker_lstm(
        signature,
        stock_data["Close"],
        lookback=lookback,
        horizon=horizon,
        epochs=epochs,
    )


@st.cache_data(ttl=3600, show_spinner=False)
def _cached_ticker_rf_risk(
    signature: tuple[str, str, str, int, float],
    _features: pd.DataFrame,
) -> TickerRFRiskAnalysis:
    del signature
    try:
        risk_result = train_random_forest_risk(_features)
        return TickerRFRiskAnalysis(
            available=True,
            reason=(
                f"Evaluated across {risk_result.fold_count} purged walk-forward folds "
                f"({risk_result.test_size:,} out-of-fold sessions)."
            ),
            result=risk_result,
        )
    except ValueError as exc:
        return TickerRFRiskAnalysis(available=False, reason=str(exc))
    except Exception as exc:
        return TickerRFRiskAnalysis(
            available=False, reason=f"Random Forest risk model unavailable: {exc}"
        )


def run_ticker_rf_risk_stage(
    ticker: str,
    features: pd.DataFrame,
) -> TickerRFRiskAnalysis:
    """Run or retrieve cached per-ticker Random Forest risk classification."""
    signature = _series_signature(normalize_ticker(ticker), features)
    return _cached_ticker_rf_risk(signature, features)


def _map_risk_for_explainer(risk_label: str) -> str:
    normalized = risk_label.strip().upper()
    if normalized in {"HIGHER", "HIGH"}:
        return "HIGH"
    if normalized in {"MODERATE", "MEDIUM"}:
        return "MODERATE"
    return "LOW"


def build_decision_support(
    quote: QuoteSnapshot,
    features: pd.DataFrame,
    statistical_risk: dict[str, float | str] | None,
    pretrained: PretrainedSuiteResult,
    lstm_analysis: TickerLSTMAnalysis | None = None,
    rf_risk_analysis: TickerRFRiskAnalysis | None = None,
) -> DecisionSupportSummary:
    """Compute validated Buy/Sell/Hold decision support when all inputs are compatible."""
    latest_features = features.iloc[-1]
    rsi_val = (
        float(latest_features["RSI_14"])
        if pd.notna(latest_features.get("RSI_14"))
        else None
    )
    macd_val = (
        float(latest_features["MACD"])
        if pd.notna(latest_features.get("MACD"))
        else None
    )
    macd_sig = (
        float(latest_features["MACD_Signal"])
        if pd.notna(latest_features.get("MACD_Signal"))
        else None
    )
    sma_20 = (
        float(latest_features["SMA_20"])
        if pd.notna(latest_features.get("SMA_20"))
        else None
    )
    sma_50 = (
        float(latest_features["SMA_50"])
        if pd.notna(latest_features.get("SMA_50"))
        else None
    )

    observations: list[str] = []
    if rsi_val is not None:
        if rsi_val < 30:
            observations.append(f"RSI-14 is {rsi_val:.1f} (below 30 oversold zone).")
        elif rsi_val > 70:
            observations.append(f"RSI-14 is {rsi_val:.1f} (above 70 overbought zone).")
        else:
            observations.append(f"RSI-14 is {rsi_val:.1f} (neutral 30–70 range).")
    if macd_val is not None and macd_sig is not None:
        relation = "above" if macd_val > macd_sig else "below"
        observations.append(
            f"MACD ({macd_val:+.2f}) sits {relation} its signal line ({macd_sig:+.2f})."
        )
    if sma_20 is not None and sma_50 is not None:
        trend = "above" if sma_20 >= sma_50 else "below"
        observations.append(
            f"SMA-20 ({quote.currency}{sma_20:,.2f}) is {trend} SMA-50 ({quote.currency}{sma_50:,.2f})."
        )

    risk_label = (
        rf_risk_analysis.result.latest_prediction
        if rf_risk_analysis and rf_risk_analysis.available and rf_risk_analysis.result is not None
        else (str(statistical_risk["risk_level"]) if statistical_risk else "Moderate")
    )

    if (
        pretrained.lstm_next_day.available
        and pretrained.rf_next_day.available
        and pretrained.direction_next_day.available
        and pretrained.lstm_next_day.predicted_price is not None
        and pretrained.rf_next_day.predicted_price is not None
        and pretrained.direction_next_day.predicted_direction is not None
    ):
        rec = generate_recommendation(
            latest_price=quote.latest_close,
            lstm_price=pretrained.lstm_next_day.predicted_price,
            rf_price=pretrained.rf_next_day.predicted_price,
            direction=pretrained.direction_next_day.predicted_direction,
            risk=_map_risk_for_explainer(risk_label),
            rsi=rsi_val,
            macd=macd_val,
            macd_signal=macd_sig,
        )
        return DecisionSupportSummary(
            signal_available=True,
            recommendation=str(rec["recommendation"]),
            score=int(rec["score"]),
            explanation=str(rec["explanation"]),
            reasons=tuple(str(r) for r in rec["reasons"]),
            technical_observations=tuple(observations),
        )

    unavailable_parts = []
    if not pretrained.lstm_next_day.available:
        unavailable_parts.append("Pretrained LSTM")
    if not pretrained.rf_next_day.available:
        unavailable_parts.append("Pretrained RF Regressor")
    if not pretrained.direction_next_day.available:
        unavailable_parts.append("Pretrained Direction Classifier")

    if lstm_analysis and lstm_analysis.available and lstm_analysis.explanation is not None:
        observations.append(str(lstm_analysis.explanation["summary"]))

    return DecisionSupportSummary(
        signal_available=False,
        recommendation=None,
        score=None,
        explanation=(
            f"Composite Buy/Sell/Hold signal is unavailable for {quote.symbol} because "
            f"{', '.join(unavailable_parts)} are calibrated solely on {pretrained.trained_ticker}. "
            "Review the validated technical indicators, per-ticker risk profile, and "
            "ticker-specific LSTM diagnostics below instead of relying on uncalibrated scores."
        ),
        reasons=(),
        technical_observations=tuple(observations),
    )
