"""Historical market-data retrieval from Yahoo Finance."""

from datetime import date, timedelta
import re

import pandas as pd
import yfinance as yf


REQUIRED_COLUMNS = ("Open", "High", "Low", "Close", "Volume")
TICKER_PATTERN = re.compile(r"[A-Z0-9][A-Z0-9.^=_-]{0,19}\Z")


def normalize_ticker(ticker: str) -> str:
    """Normalize and validate one Yahoo Finance ticker symbol."""
    if not isinstance(ticker, str):
        raise ValueError("Enter one stock ticker symbol, such as AAPL or RELIANCE.NS.")

    symbol = ticker.strip().upper()
    if not TICKER_PATTERN.fullmatch(symbol):
        raise ValueError(
            "Enter one valid Yahoo Finance ticker (for example AAPL, MSFT, "
            "RELIANCE.NS, TCS.NS, or INFY.NS). Do not enter multiple symbols."
        )
    return symbol


def fetch_stock_data(
    ticker: str,
    start_date: date | str,
    end_date: date | str,
) -> pd.DataFrame:
    """Fetch daily, split/dividend-adjusted OHLCV data for a ticker."""
    symbol = normalize_ticker(ticker)

    try:
        start = pd.Timestamp(start_date).date()
        end = pd.Timestamp(end_date).date()
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Enter valid start and end dates.") from exc
    if start >= end:
        raise ValueError("The start date must be earlier than the end date.")

    try:
        data = yf.download(
            tickers=symbol,
            start=start.isoformat(),
            # Yahoo Finance treats end as exclusive; include the selected final day.
            end=(end + timedelta(days=1)).isoformat(),
            auto_adjust=True,
            progress=False,
            threads=False,
            timeout=15,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Yahoo Finance request failed for {symbol}. Check your network connection "
            f"and try again. Details: {exc}"
        ) from exc

    if data is None or data.empty:
        raise ValueError(
            f"No historical data is available for {symbol} from {start} through {end}. "
            "Check the ticker and date range, then try again."
        )

    if isinstance(data.columns, pd.MultiIndex):
        data.columns = data.columns.get_level_values(0)
    data = data.loc[:, ~data.columns.duplicated()]

    missing = [column for column in REQUIRED_COLUMNS if column not in data.columns]
    if missing:
        raise ValueError(
            "Yahoo Finance returned an unexpected data format; "
            f"missing columns: {', '.join(missing)}."
        )

    result = data.loc[:, list(REQUIRED_COLUMNS)].copy()
    result.index = pd.to_datetime(result.index)
    if result.index.tz is not None:
        result.index = result.index.tz_localize(None)
    result.index.name = "Date"
    return result.sort_index()
