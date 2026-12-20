"""One-time trainer for StockScope's 4-company Hybrid RF + LSTM models.

Downloads 5 years of adjusted Yahoo Finance data, stores historical prices in
stockscope.db, trains separate Random Forest + LSTM models per company using a
strict chronological 70/15/15 split with validation-based inverse-RMSE weights,
and saves isolated artifacts under trained_models/hybrid/<SYMBOL>/.

Does NOT overwrite legacy Reliance artifacts in trained_models/ or project root.
"""

from __future__ import annotations

from datetime import date, timedelta

from data_collection import fetch_stock_data
from preprocessing import clean_stock_data
from services.database import init_database, save_historical_prices
from services.hybrid_forecasting import (
    SUPPORTED_HYBRID_TICKERS,
    train_and_save_company_hybrid,
)


def main() -> None:
    init_database()
    end_date = date.today()
    start_date = end_date - timedelta(days=5 * 365)

    for symbol in SUPPORTED_HYBRID_TICKERS:
        print(f"\n=== Training Hybrid RF + LSTM for {symbol} ===")
        raw = fetch_stock_data(symbol, start_date, end_date)
        cleaned = clean_stock_data(raw)
        saved_rows = save_historical_prices(symbol, cleaned)
        print(
            f"Fetched {len(cleaned)} clean sessions "
            f"({cleaned.index[0].date()} -> {cleaned.index[-1].date()}), saved {saved_rows} rows to SQLite."
        )
        meta = train_and_save_company_hybrid(symbol, cleaned, lookback=60, epochs=18, random_state=42)
        tm = meta["test_metrics"]
        print(f"Weights (val inverse-RMSE): RF={meta['rf_weight']:.3f}, LSTM={meta['lstm_weight']:.3f}")
        print(
            f"Untouched Test RF:     MAE=₹{tm['random_forest']['mae']:.2f}, "
            f"RMSE=₹{tm['random_forest']['rmse']:.2f}, R²={tm['random_forest']['r2']:.3f}"
        )
        print(
            f"Untouched Test LSTM:   MAE=₹{tm['lstm']['mae']:.2f}, "
            f"RMSE=₹{tm['lstm']['rmse']:.2f}, R²={tm['lstm']['r2']:.3f}"
        )
        print(
            f"Untouched Test Hybrid: MAE=₹{tm['hybrid']['mae']:.2f}, "
            f"RMSE=₹{tm['hybrid']['rmse']:.2f}, R²={tm['hybrid']['r2']:.3f} | "
            f"Beats both on RMSE: {meta['hybrid_beats_both_on_test_rmse']}"
        )


if __name__ == "__main__":
    main()
