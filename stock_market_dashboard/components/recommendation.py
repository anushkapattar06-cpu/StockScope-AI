"""Buy/Sell/Hold Recommendation placeholder module."""

import streamlit as st

from components.data_loader import (
    get_integration_statuses,
    get_recommendation_placeholder,
)
from components.theme import render_status_row


def render_recommendation_signal_card() -> None:
    """Render the Buy/Sell/Hold demo placeholder box."""
    rec = get_recommendation_placeholder()
    st.markdown(
        f"""
        <div class="signal-box">
            <div class="fin-card-label">Buy / Sell / Hold Demo Signal (Placeholder)</div>
            <div class="signal-badge">{rec['signal']}</div>
            <div class="fin-card-sub">{rec['subtext']}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_recommendation_page() -> None:
    """Render the Buy/Sell/Hold Recommendation navigation view."""
    st.subheader("Buy / Sell / Hold Recommendation — RELIANCE.NS")
    st.caption(
        "Placeholder decision panel. Live recommendations will combine Random Forest, "
        "LSTM trend direction, and News Sentiment once all teammate outputs are ready."
    )

    render_recommendation_signal_card()
    st.markdown("#### Required Inputs Before Signal Activation")
    for status in get_integration_statuses():
        render_status_row(
            status_label=status.status_text,
            detail=f"Owner: {status.owner} | Expected: {status.expected_files}",
            is_ready=status.is_ready,
        )
