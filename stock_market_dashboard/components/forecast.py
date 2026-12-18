"""Shared Actual-vs-Predicted chart helpers and combined Stock Price Forecast view."""

from typing import Optional
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from components.data_loader import (
    STOCK_SYMBOL,
    load_lstm_results,
    load_random_forest_results,
)
from components.theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    ACCENT_GREEN,
    create_placeholder_chart,
    render_kpi_card,
    style_plotly_dark,
)


def build_actual_vs_predicted_chart(
    df: Optional[pd.DataFrame],
    model_label: str,
    owner: str,
    expected_file: str,
    height: int = 380,
) -> go.Figure:
    """Build an Actual vs Predicted line chart or an honest placeholder chart."""
    if df is None:
        return create_placeholder_chart(
            title=f"{STOCK_SYMBOL} — {model_label}: Actual vs Predicted Price",
            awaiting_message=f"Awaiting {model_label} predictions from {owner} ({expected_file})",
            chart_type="actual_vs_predicted",
            x_label="Date",
            y_label="Price (INR)",
            height=height,
        )

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Actual_Close"],
            mode="lines",
            name="Actual Price",
            line={"color": ACCENT_CYAN, "width": 2},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["Date"],
            y=df["Predicted_Close"],
            mode="lines",
            name=f"{model_label} Predicted",
            line={"color": ACCENT_AMBER, "width": 2, "dash": "dash"},
        )
    )
    style_plotly_dark(
        fig, f"{STOCK_SYMBOL} — {model_label}: Actual vs Predicted", height=height
    )
    fig.update_xaxes(title_text="Date")
    fig.update_yaxes(title_text="Price (INR)")
    return fig


def render_model_results_section(
    title: str,
    model_label: str,
    owner: str,
    expected_file: str,
    df: Optional[pd.DataFrame],
) -> None:
    """Shared layout for Random Forest and LSTM model result views."""
    st.subheader(title)
    st.caption(
        f"Integration placeholder for {owner}'s model output (`{expected_file}`). "
        "No ML models are trained or simulated on Day 1."
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        render_kpi_card(
            "Model Integration Status",
            "Loaded" if df is not None else f"Awaiting {owner}",
            expected_file,
            accent_color=ACCENT_GREEN if df is not None else ACCENT_AMBER,
        )
    with col2:
        render_kpi_card(
            "Evaluation Metrics (RMSE / MAE)",
            "--",
            f"Populated once {owner} supplies predictions",
        )
    with col3:
        render_kpi_card(
            "Prediction Horizon",
            f"{len(df)} points" if df is not None else "--",
            "Expected: Date, Actual_Close, Predicted_Close",
        )

    st.plotly_chart(
        build_actual_vs_predicted_chart(df, model_label, owner, expected_file),
        width="stretch",
    )


def render_forecast_page() -> None:
    """Render combined Stock Price Forecast view comparing RF and LSTM placeholders."""
    st.subheader("Stock Price Forecast — Model Comparison (RELIANCE.NS)")
    st.caption(
        "Unified forecast workspace combining Random Forest (Anushka) and LSTM (Swaroop) outputs."
    )

    rf_df = load_random_forest_results()
    lstm_df = load_lstm_results()

    col1, col2 = st.columns(2)
    with col1:
        st.plotly_chart(
            build_actual_vs_predicted_chart(
                rf_df,
                model_label="Random Forest",
                owner="Anushka",
                expected_file="data/random_forest_predictions.csv",
                height=340,
            ),
            width="stretch",
        )
    with col2:
        st.plotly_chart(
            build_actual_vs_predicted_chart(
                lstm_df,
                model_label="LSTM",
                owner="Swaroop",
                expected_file="data/lstm_predictions.csv",
                height=340,
            ),
            width="stretch",
        )
