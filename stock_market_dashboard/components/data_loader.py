"""Integration-ready data loader placeholders for teammate deliverables."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import pandas as pd

STOCK_NAME = "Reliance Industries"
STOCK_SYMBOL = "RELIANCE.NS"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


@dataclass(frozen=True)
class IntegrationStatus:
    """Represents the readiness state of a teammate's data/model deliverable."""

    key: str
    status_text: str
    owner: str
    expected_files: str
    is_ready: bool


def _load_csv_if_ready(
    filename: str,
    required_columns: Optional[List[str]] = None,
) -> Optional[pd.DataFrame]:
    """Load a CSV from data/ when present and valid; return None if awaiting delivery."""
    file_path = DATA_DIR / filename
    if not file_path.exists():
        return None

    df = pd.read_csv(file_path)
    if df.empty:
        return None
    if required_columns and not set(required_columns).issubset(df.columns):
        return None
    return df


def load_historical_data() -> Optional[pd.DataFrame]:
    """Load Reliance Industries historical OHLCV dataset (owner: Bharathi)."""
    return _load_csv_if_ready(
        "historical_reliance.csv",
        required_columns=["Date", "Close", "Volume"],
    )


def load_random_forest_results() -> Optional[pd.DataFrame]:
    """Load Random Forest actual vs predicted series (owner: Anushka)."""
    return _load_csv_if_ready(
        "random_forest_predictions.csv",
        required_columns=["Date", "Actual_Close", "Predicted_Close"],
    )


def load_lstm_results() -> Optional[pd.DataFrame]:
    """Load LSTM actual vs predicted series (owner: Swaroop)."""
    return _load_csv_if_ready(
        "lstm_predictions.csv",
        required_columns=["Date", "Actual_Close", "Predicted_Close"],
    )


def load_news_sentiment() -> Optional[pd.DataFrame]:
    """Load Reliance news sentiment distribution table (owner: Swaroop)."""
    return _load_csv_if_ready(
        "news_sentiment.csv",
        required_columns=["Sentiment"],
    )


def get_integration_statuses() -> List[IntegrationStatus]:
    """Return current integration readiness for each required team module."""
    hist_ready = load_historical_data() is not None
    rf_ready = load_random_forest_results() is not None
    lstm_ready = load_lstm_results() is not None
    sentiment_ready = load_news_sentiment() is not None
    swaroop_ready = lstm_ready and sentiment_ready

    return [
        IntegrationStatus(
            key="historical",
            status_text=(
                "Historical Dataset: Ready"
                if hist_ready
                else "Historical Dataset: Awaiting Bharathi"
            ),
            owner="Bharathi",
            expected_files="data/historical_reliance.csv",
            is_ready=hist_ready,
        ),
        IntegrationStatus(
            key="random_forest",
            status_text=(
                "Random Forest: Ready"
                if rf_ready
                else "Random Forest: Awaiting Anushka"
            ),
            owner="Anushka",
            expected_files="data/random_forest_predictions.csv",
            is_ready=rf_ready,
        ),
        IntegrationStatus(
            key="lstm_sentiment",
            status_text=(
                "LSTM and Sentiment: Ready"
                if swaroop_ready
                else "LSTM and Sentiment: Awaiting Swaroop"
            ),
            owner="Swaroop",
            expected_files="data/lstm_predictions.csv & data/news_sentiment.csv",
            is_ready=swaroop_ready,
        ),
    ]


def get_price_kpi_placeholders() -> Dict[str, str]:
    """Return Reliance stock price & daily change KPIs (placeholders until data arrives)."""
    df = load_historical_data()
    if df is None or len(df) < 2:
        return {
            "price": "-- INR",
            "price_note": "Awaiting Historical Dataset (Bharathi)",
            "daily_change": "--",
            "change_note": "No live or sample values shown",
        }

    latest_close = float(df["Close"].iloc[-1])
    prev_close = float(df["Close"].iloc[-2])
    diff = latest_close - prev_close
    pct = (diff / prev_close) * 100 if prev_close else 0.0
    sign = "+" if diff >= 0 else ""
    return {
        "price": f"INR {latest_close:,.2f}",
        "price_note": f"Latest Close ({df['Date'].iloc[-1]})",
        "daily_change": f"{sign}{diff:,.2f} ({sign}{pct:.2f}%)",
        "change_note": "Day-over-day change",
    }


def get_recommendation_placeholder() -> Dict[str, str]:
    """Return placeholder Buy/Sell/Hold state until all team outputs are integrated."""
    statuses = get_integration_statuses()
    all_ready = all(item.is_ready for item in statuses)
    if not all_ready:
        return {
            "signal": "PENDING INTEGRATION",
            "subtext": "Demo Placeholder — Buy / Sell / Hold signal activates after RF, LSTM & Sentiment integration.",
        }
    return {
        "signal": "READY FOR SIGNAL RULE",
        "subtext": "All inputs loaded. Connect final scoring logic in components/recommendation.py.",
    }
