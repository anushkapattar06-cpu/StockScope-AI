"""Collaborative Hybrid Forecasting Engine: Random Forest Regressor + LSTM.

Both models share:
- The exact same chronological 70% Train / 15% Validation / 15% Untouched Test split.
- The exact same target: next-trading-day closing price (Close[t+1]) in native INR units.
- Validation-based ensemble weights derived via inverse-RMSE (no arbitrary weights).
- Zero data leakage: scalers and regressors are fit strictly on the training split.
- Separate saved artifacts per company under trained_models/hybrid/<SYMBOL>/.

Existing legacy Reliance artifacts in trained_models/ and project root are NOT touched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import MinMaxScaler

from data_collection import normalize_ticker
from evaluation import evaluate_forecast

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HYBRID_MODELS_DIR = PROJECT_ROOT / "trained_models" / "hybrid"

DEFAULT_LOOKBACK = 60
SUPPORTED_HYBRID_TICKERS: tuple[str, ...] = (
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "BAJFINANCE.NS",
)

# Relative/stationary features for Random Forest so it generalizes smoothly to
# new price levels without tree-leaf extrapolation ceiling issues!
RF_FEATURE_NAMES: tuple[str, ...] = (
    "ret_1",
    "ret_5",
    "ret_10",
    "ma5_gap",
    "ma10_gap",
    "ma20_gap",
    "ma50_gap",
    "vol_20",
    "rsi_14",
    "macd_gap",
    "range_pct",
    "lag1_ret",
    "lag2_ret",
    "lag3_ret",
)


@dataclass(frozen=True)
class HybridForecastOutput:
    """Loaded metadata plus live recursive forecasts from RF, LSTM, and Hybrid."""

    symbol: str
    available: bool
    reason: str
    as_of_date: str = ""
    horizon_days: int = 10
    latest_close: float = 0.0
    rf_next_day: float = 0.0
    lstm_next_day: float = 0.0
    hybrid_next_day: float = 0.0
    rf_horizon_final: float = 0.0
    lstm_horizon_final: float = 0.0
    hybrid_horizon_final: float = 0.0
    rf_weight: float = 0.0
    lstm_weight: float = 0.0
    future_dates: list[str] = field(default_factory=list)
    rf_series: list[float] = field(default_factory=list)
    lstm_series: list[float] = field(default_factory=list)
    hybrid_series: list[float] = field(default_factory=list)
    test_dates: list[str] = field(default_factory=list)
    test_actual: list[float] = field(default_factory=list)
    test_rf: list[float] = field(default_factory=list)
    test_lstm: list[float] = field(default_factory=list)
    test_hybrid: list[float] = field(default_factory=list)
    rf_metrics: dict[str, float] = field(default_factory=dict)
    lstm_metrics: dict[str, float] = field(default_factory=dict)
    hybrid_metrics: dict[str, float] = field(default_factory=dict)
    validation_metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    hybrid_beats_both: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


def company_model_dir(symbol: str) -> Path:
    """Safe directory path for a company's isolated hybrid model artifacts."""
    safe_name = normalize_ticker(symbol).replace(".", "_")
    return HYBRID_MODELS_DIR / safe_name


def has_trained_hybrid_models(symbol: str) -> bool:
    """Return True if all four per-company hybrid artifacts exist on disk."""
    folder = company_model_dir(symbol)
    return all(
        (folder / name).exists()
        for name in ("rf_model.pkl", "lstm_model.keras", "lstm_scaler.pkl", "metadata.json")
    )


def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, min_periods=period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(~((loss == 0) & (gain > 0)), 100.0)
    return rsi.fillna(50.0)


def build_rf_feature_frame(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """Build stationary technical features at day t predicting next-day return.

    Predicting next-day return (Close[t+1] / Close[t] - 1) and reconstructing
    Close[t+1] = Close[t] * (1 + r_hat) prevents tree-based ceiling clipping
    when a stock trades at new all-time highs or lows.
    """
    close = pd.to_numeric(ohlcv["Close"], errors="coerce")
    high = pd.to_numeric(ohlcv["High"], errors="coerce")
    low = pd.to_numeric(ohlcv["Low"], errors="coerce")

    ret_1 = close.pct_change()
    ma_5 = close.rolling(5).mean()
    ma_10 = close.rolling(10).mean()
    ma_20 = close.rolling(20).mean()
    ma_50 = close.rolling(50).mean()
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    macd = ema_12 - ema_26
    macd_signal = macd.ewm(span=9, adjust=False).mean()

    frame = pd.DataFrame(
        {
            "ret_1": ret_1,
            "ret_5": close.pct_change(5),
            "ret_10": close.pct_change(10),
            "ma5_gap": close / ma_5 - 1.0,
            "ma10_gap": close / ma_10 - 1.0,
            "ma20_gap": close / ma_20 - 1.0,
            "ma50_gap": close / ma_50 - 1.0,
            "vol_20": ret_1.rolling(20).std() * np.sqrt(252),
            "rsi_14": (_compute_rsi(close) - 50.0) / 50.0,
            "macd_gap": (macd - macd_signal) / close,
            "range_pct": (high - low) / close,
            "lag1_ret": ret_1.shift(1),
            "lag2_ret": ret_1.shift(2),
            "lag3_ret": ret_1.shift(3),
            "Close": close,
            "Target_Return": close.shift(-1) / close - 1.0,
            "Target_Close": close.shift(-1),
            "Target_Date": pd.Series(ohlcv.index, index=ohlcv.index).shift(-1),
        },
        index=ohlcv.index,
    )
    return frame.replace([np.inf, -np.inf], np.nan)


def _compute_validation_weights(rf_rmse_val: float, lstm_rmse_val: float) -> tuple[float, float]:
    """Compute inverse-RMSE weights strictly from the validation split."""
    eps = 1e-9
    inv_rf = 1.0 / max(rf_rmse_val, eps)
    inv_lstm = 1.0 / max(lstm_rmse_val, eps)
    total = inv_rf + inv_lstm
    w_rf = float(inv_rf / total)
    w_lstm = float(1.0 - w_rf)
    return w_rf, w_lstm


def _build_lstm_sequences(
    scaled_values: np.ndarray,
    indices: np.ndarray,
    lookback: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (X, y) sequences predicting scaled_values[target_idx] from [target_idx-lookback : target_idx]."""
    xs, ys = [], []
    for target_idx in indices:
        xs.append(scaled_values[target_idx - lookback : target_idx])
        ys.append(scaled_values[target_idx, 0])
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.float32)


def train_and_save_company_hybrid(
    symbol: str,
    ohlcv: pd.DataFrame,
    *,
    lookback: int = DEFAULT_LOOKBACK,
    epochs: int = 20,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train Random Forest + LSTM collaboratively on one company and persist artifacts."""
    import tensorflow as tf
    from tensorflow.keras import Sequential
    from tensorflow.keras.callbacks import EarlyStopping
    from tensorflow.keras.layers import Dense, Dropout, Input, LSTM

    sym = normalize_ticker(symbol)
    feat_df = build_rf_feature_frame(ohlcv)
    required_cols = list(RF_FEATURE_NAMES) + ["Close", "Target_Return", "Target_Close"]
    valid = feat_df.dropna(subset=required_cols).copy()

    # Align indices in original ohlcv so LSTM has lookback sessions strictly before target.
    orig_pos_map = {ts: i for i, ts in enumerate(ohlcv.index)}
    valid["orig_idx"] = [orig_pos_map[ts] for ts in valid.index]
    valid = valid[valid["orig_idx"] + 1 >= lookback].copy()

    if len(valid) < 250:
        raise ValueError(
            f"Not enough aligned sessions for {sym} hybrid training (got {len(valid)}, need >=250)."
        )

    n = len(valid)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)

    train_df = valid.iloc[:train_end]
    val_df = valid.iloc[train_end:val_end]
    test_df = valid.iloc[val_end:]

    # 1) Fit Random Forest Regressor on next-day return strictly on Train split.
    rf = RandomForestRegressor(
        n_estimators=220,
        max_depth=8,
        min_samples_leaf=8,
        max_features="sqrt",
        random_state=random_state,
        n_jobs=-1,
    )
    rf.fit(train_df[list(RF_FEATURE_NAMES)].to_numpy(dtype=float), train_df["Target_Return"].to_numpy(dtype=float))

    def _rf_predict_prices(part: pd.DataFrame) -> np.ndarray:
        pred_ret = rf.predict(part[list(RF_FEATURE_NAMES)].to_numpy(dtype=float))
        return part["Close"].to_numpy(dtype=float) * (1.0 + pred_ret)

    rf_val_pred = _rf_predict_prices(val_df)
    rf_test_pred = _rf_predict_prices(test_df)

    # 2) Fit LSTM Neural Network strictly on Train split closes (no leakage).
    close_all = pd.to_numeric(ohlcv["Close"], errors="coerce").to_numpy(dtype=float).reshape(-1, 1)
    max_train_target_pos = int(train_df["orig_idx"].max()) + 1
    scaler = MinMaxScaler()
    scaler.fit(close_all[: max_train_target_pos + 1])
    scaled_all = scaler.transform(close_all)

    train_target_indices = train_df["orig_idx"].to_numpy(dtype=int) + 1
    val_target_indices = val_df["orig_idx"].to_numpy(dtype=int) + 1
    test_target_indices = test_df["orig_idx"].to_numpy(dtype=int) + 1

    x_train, y_train = _build_lstm_sequences(scaled_all, train_target_indices, lookback)
    x_val, y_val = _build_lstm_sequences(scaled_all, val_target_indices, lookback)
    x_test, _ = _build_lstm_sequences(scaled_all, test_target_indices, lookback)

    tf.keras.utils.set_random_seed(random_state)
    lstm_model = Sequential(
        [
            Input(shape=(lookback, 1)),
            LSTM(32, return_sequences=True),
            Dropout(0.1),
            LSTM(16),
            Dense(1),
        ]
    )
    lstm_model.compile(optimizer="adam", loss="mean_squared_error")
    lstm_model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=epochs,
        batch_size=32,
        callbacks=[EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)],
        shuffle=False,
        verbose=0,
    )

    lstm_val_pred = scaler.inverse_transform(lstm_model.predict(x_val, verbose=0)).ravel()
    lstm_test_pred = scaler.inverse_transform(lstm_model.predict(x_test, verbose=0)).ravel()

    actual_val = val_df["Target_Close"].to_numpy(dtype=float)
    actual_test = test_df["Target_Close"].to_numpy(dtype=float)
    test_target_dates = [pd.Timestamp(d).strftime("%Y-%m-%d") for d in test_df["Target_Date"]]

    # 3) Compute validation metrics and derive validation-based ensemble weights.
    rf_val_metrics = evaluate_forecast(actual_val, rf_val_pred)
    lstm_val_metrics = evaluate_forecast(actual_val, lstm_val_pred)
    w_rf, w_lstm = _compute_validation_weights(rf_val_metrics["rmse"], lstm_val_metrics["rmse"])
    hybrid_val_pred = w_rf * rf_val_pred + w_lstm * lstm_val_pred
    hybrid_val_metrics = evaluate_forecast(actual_val, hybrid_val_pred)

    # 4) Evaluate ALL THREE on the completely untouched Test split.
    hybrid_test_pred = w_rf * rf_test_pred + w_lstm * lstm_test_pred
    rf_test_metrics = evaluate_forecast(actual_test, rf_test_pred)
    lstm_test_metrics = evaluate_forecast(actual_test, lstm_test_pred)
    hybrid_test_metrics = evaluate_forecast(actual_test, hybrid_test_pred)

    hybrid_beats_both = bool(
        hybrid_test_metrics["rmse"] < min(rf_test_metrics["rmse"], lstm_test_metrics["rmse"])
    )

    folder = company_model_dir(sym)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(rf, folder / "rf_model.pkl")
    lstm_model.save(folder / "lstm_model.keras")
    joblib.dump(scaler, folder / "lstm_scaler.pkl")

    metadata: dict[str, Any] = {
        "symbol": sym,
        "trained_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "data_start": pd.Timestamp(ohlcv.index[0]).strftime("%Y-%m-%d"),
        "data_end": pd.Timestamp(ohlcv.index[-1]).strftime("%Y-%m-%d"),
        "total_aligned_samples": int(n),
        "split_sizes": {
            "train": int(len(train_df)),
            "validation": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "lookback": int(lookback),
        "rf_features": list(RF_FEATURE_NAMES),
        "rf_weight": round(w_rf, 6),
        "lstm_weight": round(w_lstm, 6),
        "weighting_method": "Inverse-RMSE computed strictly on the chronological validation split.",
        "validation_metrics": {
            "random_forest": rf_val_metrics,
            "lstm": lstm_val_metrics,
            "hybrid": hybrid_val_metrics,
        },
        "test_metrics": {
            "random_forest": rf_test_metrics,
            "lstm": lstm_test_metrics,
            "hybrid": hybrid_test_metrics,
        },
        "hybrid_beats_both_on_test_rmse": hybrid_beats_both,
        "test_sample": {
            "dates": test_target_dates,
            "actual": [round(float(x), 4) for x in actual_test],
            "rf": [round(float(x), 4) for x in rf_test_pred],
            "lstm": [round(float(x), 4) for x in lstm_test_pred],
            "hybrid": [round(float(x), 4) for x in hybrid_test_pred],
        },
    }
    (folder / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    load_company_hybrid_bundle.cache_clear()
    return metadata


@lru_cache(maxsize=8)
def load_company_hybrid_bundle(symbol: str) -> dict[str, Any] | None:
    """Load and cache one company's isolated RF, LSTM, scaler, and metadata."""
    sym = normalize_ticker(symbol)
    if not has_trained_hybrid_models(sym):
        return None
    folder = company_model_dir(sym)
    from tensorflow.keras.models import load_model

    rf_model = joblib.load(folder / "rf_model.pkl")
    lstm_model = load_model(folder / "lstm_model.keras")
    scaler = joblib.load(folder / "lstm_scaler.pkl")
    metadata = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
    if metadata.get("symbol") != sym:
        raise ValueError(f"Model artifact mismatch: expected {sym}, found {metadata.get('symbol')}.")
    return {
        "rf_model": rf_model,
        "lstm_model": lstm_model,
        "scaler": scaler,
        "metadata": metadata,
    }


def _rf_recursive_forecast(
    rf_model: Any,
    ohlcv: pd.DataFrame,
    horizon_days: int,
) -> list[float]:
    """Roll Random Forest return predictions forward across horizon_days business days."""
    work = ohlcv[["Open", "High", "Low", "Close", "Volume"]].copy()
    preds: list[float] = []
    last_date = pd.Timestamp(work.index[-1])
    future_dates = pd.bdate_range(last_date + pd.offsets.BDay(1), periods=horizon_days)

    for next_dt in future_dates:
        feat_df = build_rf_feature_frame(work)
        latest_row = feat_df.iloc[[-1]][list(RF_FEATURE_NAMES)]
        if latest_row.isna().any().any():
            last_close = float(work["Close"].iloc[-1])
            preds.append(last_close)
            continue
        pred_ret = float(rf_model.predict(latest_row.to_numpy(dtype=float))[0])
        # Clamp extreme single-step recursive blowups for numerical sanity.
        pred_ret = float(np.clip(pred_ret, -0.08, 0.08))
        last_close = float(work["Close"].iloc[-1])
        next_close = max(1.0, last_close * (1.0 + pred_ret))
        preds.append(next_close)
        avg_range = float(((work["High"] - work["Low"]) / work["Close"]).tail(20).mean())
        work.loc[next_dt] = {
            "Open": last_close,
            "High": next_close * (1.0 + max(avg_range, 0.005) * 0.5),
            "Low": next_close * (1.0 - max(avg_range, 0.005) * 0.5),
            "Close": next_close,
            "Volume": float(work["Volume"].tail(20).mean()),
        }
    return preds


def _lstm_recursive_forecast(
    lstm_model: Any,
    scaler: Any,
    close_series: pd.Series,
    lookback: int,
    horizon_days: int,
) -> list[float]:
    """Roll LSTM closing-price predictions forward across horizon_days business days."""
    closes = pd.to_numeric(close_series, errors="coerce").dropna().to_numpy(dtype=float).reshape(-1, 1)
    scaled_window = scaler.transform(closes[-lookback:]).reshape(1, lookback, 1).astype(np.float32)
    future_scaled: list[float] = []
    for _ in range(horizon_days):
        nxt = float(lstm_model.predict(scaled_window, verbose=0)[0, 0])
        future_scaled.append(nxt)
        scaled_window = np.concatenate(
            [scaled_window[:, 1:, :], np.array([[[nxt]]], dtype=np.float32)],
            axis=1,
        )
    future_prices = scaler.inverse_transform(np.asarray(future_scaled).reshape(-1, 1)).ravel()
    return [max(1.0, float(v)) for v in future_prices]


def run_company_hybrid_forecast(
    symbol: str,
    ohlcv: pd.DataFrame,
    horizon_days: int = 10,
) -> HybridForecastOutput:
    """Load the selected company's saved RF & LSTM models and return hybrid forecasts."""
    sym = normalize_ticker(symbol)
    if not has_trained_hybrid_models(sym):
        return HybridForecastOutput(
            symbol=sym,
            available=False,
            reason=(
                f"Trained hybrid Random Forest + LSTM models are not available for {sym}. "
                "StockScope will never substitute another company's model. "
                "Currently trained companies: RELIANCE.NS, TCS.NS, INFY.NS, BAJFINANCE.NS."
            ),
        )

    if ohlcv is None or len(ohlcv) < DEFAULT_LOOKBACK + 5:
        return HybridForecastOutput(
            symbol=sym,
            available=False,
            reason=f"At least {DEFAULT_LOOKBACK + 5} historical trading sessions are required for {sym}.",
        )

    try:
        bundle = load_company_hybrid_bundle(sym)
        if bundle is None:
            raise FileNotFoundError(f"Hybrid bundle missing for {sym}.")
        meta = bundle["metadata"]
        lookback = int(meta.get("lookback", DEFAULT_LOOKBACK))
        w_rf = float(meta["rf_weight"])
        w_lstm = float(meta["lstm_weight"])

        rf_series = _rf_recursive_forecast(bundle["rf_model"], ohlcv, horizon_days)
        lstm_series = _lstm_recursive_forecast(
            bundle["lstm_model"], bundle["scaler"], ohlcv["Close"], lookback, horizon_days
        )
        hybrid_series = [w_rf * r + w_lstm * l for r, l in zip(rf_series, lstm_series)]

        last_date = pd.Timestamp(ohlcv.index[-1])
        future_dates = [
            d.strftime("%Y-%m-%d")
            for d in pd.bdate_range(last_date + pd.offsets.BDay(1), periods=horizon_days)
        ]
        test_sample = meta.get("test_sample", {})
        test_metrics = meta.get("test_metrics", {})

        return HybridForecastOutput(
            symbol=sym,
            available=True,
            reason=f"Loaded isolated {sym} Random Forest + LSTM ensemble models.",
            as_of_date=last_date.strftime("%Y-%m-%d"),
            horizon_days=int(horizon_days),
            latest_close=float(ohlcv["Close"].iloc[-1]),
            rf_next_day=float(rf_series[0]),
            lstm_next_day=float(lstm_series[0]),
            hybrid_next_day=float(hybrid_series[0]),
            rf_horizon_final=float(rf_series[-1]),
            lstm_horizon_final=float(lstm_series[-1]),
            hybrid_horizon_final=float(hybrid_series[-1]),
            rf_weight=w_rf,
            lstm_weight=w_lstm,
            future_dates=future_dates,
            rf_series=rf_series,
            lstm_series=lstm_series,
            hybrid_series=hybrid_series,
            test_dates=list(test_sample.get("dates", [])),
            test_actual=list(test_sample.get("actual", [])),
            test_rf=list(test_sample.get("rf", [])),
            test_lstm=list(test_sample.get("lstm", [])),
            test_hybrid=list(test_sample.get("hybrid", [])),
            rf_metrics=dict(test_metrics.get("random_forest", {})),
            lstm_metrics=dict(test_metrics.get("lstm", {})),
            hybrid_metrics=dict(test_metrics.get("hybrid", {})),
            validation_metrics=dict(meta.get("validation_metrics", {})),
            hybrid_beats_both=bool(meta.get("hybrid_beats_both_on_test_rmse", False)),
            metadata=meta,
        )
    except Exception as exc:
        return HybridForecastOutput(
            symbol=sym,
            available=False,
            reason=f"Could not run hybrid forecast for {sym}: {exc}",
        )


def get_cached_hybrid_forecast(
    symbol: str,
    ohlcv: pd.DataFrame,
    horizon_days: int = 10,
) -> HybridForecastOutput:
    """Cache RF + LSTM recursive inference by (symbol, latest_date, row_count, horizon_days)."""
    import streamlit as st

    @st.cache_data(ttl=1800, show_spinner=False)
    def _cached_run(
        sym_key: str,
        last_date_key: str,
        row_count: int,
        horizon: int,
        _df: pd.DataFrame,
    ) -> HybridForecastOutput:
        return run_company_hybrid_forecast(sym_key, _df, horizon_days=horizon)

    sym = normalize_ticker(symbol)
    last_dt = str(ohlcv.index[-1]) if ohlcv is not None and not ohlcv.empty else ""
    rows = len(ohlcv) if ohlcv is not None else 0
    return _cached_run(sym, last_dt, rows, int(horizon_days), ohlcv)
