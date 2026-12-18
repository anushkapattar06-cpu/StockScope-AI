"""Main Streamlit entrypoint for the AI-Powered Stock Market Dashboard (RELIANCE.NS)."""

from typing import Callable, Dict
import streamlit as st

from components.data_loader import (
    STOCK_NAME,
    STOCK_SYMBOL,
    get_integration_statuses,
)
from components.forecast import render_forecast_page
from components.historical import render_historical_page
from components.lstm import render_lstm_page
from components.overview import render_overview_page
from components.random_forest import render_random_forest_page
from components.recommendation import render_recommendation_page
from components.sentiment import render_sentiment_page
from components.theme import apply_dark_theme, render_dashboard_header

PAGES: Dict[str, Callable[[], None]] = {
    "Dashboard Overview": render_overview_page,
    "Historical Stock Analysis": render_historical_page,
    "Stock Price Forecast": render_forecast_page,
    "Random Forest Results": render_random_forest_page,
    "LSTM Results": render_lstm_page,
    "News Sentiment Analysis": render_sentiment_page,
    "Buy/Sell/Hold Recommendation": render_recommendation_page,
}


def render_sidebar() -> str:
    """Render sidebar navigation, target stock details, and data integration statuses."""
    with st.sidebar:
        st.markdown("### Navigation")
        selected_page = st.radio(
            label="Select Dashboard Section",
            options=list(PAGES.keys()),
            label_visibility="collapsed",
        )

        st.divider()
        st.markdown("### Target Stock")
        st.markdown(f"**Company:** {STOCK_NAME}")
        st.markdown(f"**Symbol:** `{STOCK_SYMBOL}`")

        st.divider()
        st.markdown("### Data Integration Status")
        for status in get_integration_statuses():
            icon = "[Ready]" if status.is_ready else "[Pending]"
            st.caption(f"{icon} {status.status_text}")

    return selected_page


def main() -> None:
    """Configure page layout, apply dark financial theme, and route selected view."""
    st.set_page_config(
        page_title="RELIANCE.NS | AI Stock Market Dashboard",
        page_icon=":chart_with_upwards_trend:",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    apply_dark_theme()
    render_dashboard_header(STOCK_NAME, STOCK_SYMBOL)

    selected_page = render_sidebar()
    PAGES[selected_page]()


if __name__ == "__main__":
    main()
