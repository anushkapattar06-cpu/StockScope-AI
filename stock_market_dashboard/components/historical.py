"""Historical Stock Analysis view and chart builders for RELIANCE.NS."""

import plotly.graph_objects as go
import streamlit as st

from components.data_loader import STOCK_SYMBOL, load_historical_data
from components.theme import (
    ACCENT_CYAN,
    ACCENT_GREEN,
    create_placeholder_chart,
    render_kpi_card,
    style_plotly_dark,
)


def build_price_chart(height: int = 380) -> go.Figure:
    """Build Historical Stock Price line chart (or placeholder when awaiting Bharathi)."""
    df = load_historical_data()
    if df is None:
        return create_placeholder_chart(
            title=f"{STOCK_SYMBOL} — Historical Stock Price (Line Chart)",
            awaiting_message="Awaiting Historical Dataset from Bharathi (data/historical_reliance.csv)",
            chart_type="line",
            x_label="Date",
            y_label="Close Price (INR)",
            height=height,
        )

    fig = go.Figure(
        data=[
            go.Scatter(
                x=df["Date"],
                y=df["Close"],
                mode="lines",
                name="Close Price",
                line={"color": ACCENT_CYAN, "width": 2},
            )
        ]
    )
    style_plotly_dark(fig, f"{STOCK_SYMBOL} — Historical Close Price", height=height)
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Close Price (INR)")
    return fig


def build_volume_chart(height: int = 320) -> go.Figure:
    """Build Stock Trading Volume bar chart (or placeholder when awaiting Bharathi)."""
    df = load_historical_data()
    if df is None:
        return create_placeholder_chart(
            title=f"{STOCK_SYMBOL} — Trading Volume (Bar Chart)",
            awaiting_message="Awaiting Trading Volume Data from Bharathi (data/historical_reliance.csv)",
            chart_type="bar",
            x_label="Date",
            y_label="Volume (Shares)",
            height=height,
        )

    fig = go.Figure(
        data=[
            go.Bar(
                x=df["Date"],
                y=df["Volume"],
                name="Volume",
                marker_color=ACCENT_GREEN,
            )
        ]
    )
    style_plotly_dark(fig, f"{STOCK_SYMBOL} — Daily Trading Volume", height=height)
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Volume (Shares)")
    return fig


def render_historical_page() -> None:
    """Render the Historical Stock Analysis navigation view."""
    st.subheader("Historical Stock Analysis — Reliance Industries (RELIANCE.NS)")
    st.caption(
        "Integration module for Bharathi's historical dataset (`data/historical_reliance.csv`)."
    )

    df = load_historical_data()
    col1, col2, col3 = st.columns(3)
    with col1:
        render_kpi_card(
            "Dataset Records",
            f"{len(df):,}" if df is not None else "--",
            "Rows loaded" if df is not None else "Awaiting Bharathi",
            accent_color=ACCENT_CYAN,
        )
    with col2:
        render_kpi_card(
            "Date Range",
            f"{df['Date'].iloc[0]} to {df['Date'].iloc[-1]}" if df is not None else "--",
            "Historical window" if df is not None else "Awaiting Bharathi",
        )
    with col3:
        render_kpi_card(
            "Data Status",
            "Connected" if df is not None else "Awaiting Bharathi",
            "Expected: Date, Open, High, Low, Close, Volume",
        )

    st.plotly_chart(build_price_chart(), width="stretch")
    st.plotly_chart(build_volume_chart(), width="stretch")
