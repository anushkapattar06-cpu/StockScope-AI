"""News Sentiment Analysis view and summary cards (owner: Swaroop)."""

from typing import Dict
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import STOCK_SYMBOL, load_news_sentiment
from components.theme import (
    ACCENT_AMBER,
    ACCENT_GREEN,
    ACCENT_RED,
    CARD_BG,
    create_placeholder_chart,
    render_kpi_card,
    style_plotly_dark,
)


def _get_sentiment_counts() -> Dict[str, str]:
    """Compute Positive, Negative, and Neutral counts or return awaiting placeholders."""
    df = load_news_sentiment()
    if df is None:
        return {
            "Positive": "--",
            "Negative": "--",
            "Neutral": "--",
            "note": "Awaiting Swaroop (data/news_sentiment.csv)",
        }

    counts = df["Sentiment"].astype(str).str.strip().str.title().value_counts()
    return {
        "Positive": str(int(counts.get("Positive", 0))),
        "Negative": str(int(counts.get("Negative", 0))),
        "Neutral": str(int(counts.get("Neutral", 0))),
        "note": f"Based on {len(df)} analyzed articles",
    }


def build_sentiment_pie_chart(height: int = 360) -> go.Figure:
    """Build News Sentiment Distribution pie chart (or placeholder when awaiting Swaroop)."""
    df = load_news_sentiment()
    if df is None:
        return create_placeholder_chart(
            title=f"{STOCK_SYMBOL} — News Sentiment Distribution (Pie Chart)",
            awaiting_message="Placeholder Layout Only<br>Awaiting Sentiment Data (Swaroop)",
            chart_type="pie",
            height=height,
        )

    counts = df["Sentiment"].astype(str).str.strip().str.title().value_counts()
    labels = ["Positive", "Negative", "Neutral"]
    values = [int(counts.get(lbl, 0)) for lbl in labels]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.5,
                marker={
                    "colors": [ACCENT_GREEN, ACCENT_RED, ACCENT_AMBER],
                    "line": {"color": CARD_BG, "width": 2},
                },
            )
        ]
    )
    style_plotly_dark(fig, f"{STOCK_SYMBOL} — News Sentiment Distribution", height=height)
    fig.update_layout(xaxis={"visible": False}, yaxis={"visible": False})
    return fig


def render_sentiment_summary_cards() -> None:
    """Render Positive, Negative, and Neutral news summary cards."""
    counts = _get_sentiment_counts()
    col1, col2, col3 = st.columns(3)
    with col1:
        render_kpi_card(
            "Positive News",
            counts["Positive"],
            counts["note"],
            accent_color=ACCENT_GREEN,
        )
    with col2:
        render_kpi_card(
            "Negative News",
            counts["Negative"],
            counts["note"],
            accent_color=ACCENT_RED,
        )
    with col3:
        render_kpi_card(
            "Neutral News",
            counts["Neutral"],
            counts["note"],
            accent_color=ACCENT_AMBER,
        )


def render_sentiment_page() -> None:
    """Render the News Sentiment Analysis navigation view."""
    st.subheader("News Sentiment Analysis — Reliance Industries (RELIANCE.NS)")
    st.caption(
        "Integration module for Swaroop's sentiment dataset (`data/news_sentiment.csv`)."
    )
    render_sentiment_summary_cards()
    st.plotly_chart(build_sentiment_pie_chart(), width="stretch")
