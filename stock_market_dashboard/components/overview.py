"""Dashboard Overview page combining KPI placeholders, statuses, and chart previews."""

import streamlit as st

from components.data_loader import (
    get_integration_statuses,
    get_price_kpi_placeholders,
    get_recommendation_placeholder,
    load_lstm_results,
    load_random_forest_results,
)
from components.forecast import build_actual_vs_predicted_chart
from components.historical import build_price_chart, build_volume_chart
from components.sentiment import (
    build_sentiment_pie_chart,
    render_sentiment_summary_cards,
)
from components.theme import (
    ACCENT_AMBER,
    ACCENT_CYAN,
    render_kpi_card,
    render_status_row,
)


def render_overview_page() -> None:
    """Render the main Dashboard Overview landing section."""
    kpis = get_price_kpi_placeholders()
    rec = get_recommendation_placeholder()

    col1, col2, col3 = st.columns(3)
    with col1:
        render_kpi_card(
            "Reliance Stock Price (RELIANCE.NS)",
            kpis["price"],
            kpis["price_note"],
            accent_color=ACCENT_CYAN,
        )
    with col2:
        render_kpi_card(
            "Daily Price Change",
            kpis["daily_change"],
            kpis["change_note"],
        )
    with col3:
        render_kpi_card(
            "Buy / Sell / Hold Demo Signal",
            rec["signal"],
            "Demo placeholder — awaiting model & sentiment inputs",
            accent_color=ACCENT_AMBER,
        )

    st.markdown("#### Data & Model Integration Status")
    for status in get_integration_statuses():
        render_status_row(
            status_label=status.status_text,
            detail=f"Expected file: {status.expected_files}",
            is_ready=status.is_ready,
        )

    st.markdown("#### Planned Chart Previews (Placeholder Mode)")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(build_price_chart(height=320), width="stretch")
        st.plotly_chart(
            build_actual_vs_predicted_chart(
                df=load_random_forest_results(),
                model_label="Random Forest",
                owner="Anushka",
                expected_file="data/random_forest_predictions.csv",
                height=320,
            ),
            width="stretch",
        )
    with right:
        st.plotly_chart(build_volume_chart(height=320), width="stretch")
        st.plotly_chart(
            build_actual_vs_predicted_chart(
                df=load_lstm_results(),
                model_label="LSTM",
                owner="Swaroop",
                expected_file="data/lstm_predictions.csv",
                height=320,
            ),
            width="stretch",
        )

    st.markdown("#### News Sentiment Summary & Distribution")
    render_sentiment_summary_cards()
    st.plotly_chart(build_sentiment_pie_chart(height=320), width="stretch")
