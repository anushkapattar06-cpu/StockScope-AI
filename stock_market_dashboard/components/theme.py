"""Dark financial theme utilities, reusable UI cards, and Plotly chart placeholders."""

from pathlib import Path
from typing import Optional
import plotly.graph_objects as go
import streamlit as st

ASSETS_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "styles.css"

DARK_BG = "#0B111E"
CARD_BG = "#131C2E"
GRID_COLOR = "#1F2D45"
TEXT_COLOR = "#E2E8F0"
MUTED_COLOR = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
ACCENT_AMBER = "#F59E0B"
ACCENT_GREEN = "#10B981"
ACCENT_RED = "#EF4444"


def apply_dark_theme() -> None:
    """Inject the external dark financial stylesheet into the Streamlit app."""
    if ASSETS_CSS_PATH.exists():
        css = ASSETS_CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


def render_dashboard_header(stock_name: str, stock_symbol: str) -> None:
    """Render the top banner with project title, target ticker, and Day 1 status."""
    st.markdown(
        f"""
        <div class="dashboard-header">
            <div class="dashboard-title">
                AI-POWERED STOCK MARKET ANALYSIS, FORECASTING AND RECOMMENDATION SYSTEM
            </div>
            <p class="dashboard-subtitle">
                <span class="ticker-pill">{stock_name} ({stock_symbol})</span>
                <span class="mode-pill">Day 1 Integration Framework &bull; Awaiting Live/Model Outputs</span>
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str,
    subtitle: str,
    accent_color: Optional[str] = None,
) -> None:
    """Render a dark-themed financial KPI or summary card."""
    border_style = f"border-top: 3px solid {accent_color};" if accent_color else ""
    st.markdown(
        f"""
        <div class="fin-card" style="{border_style}">
            <div class="fin-card-label">{label}</div>
            <div class="fin-card-value">{value}</div>
            <div class="fin-card-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_status_row(status_label: str, detail: str, is_ready: bool = False) -> None:
    """Render a single teammate data integration status row."""
    row_class = "status-row ready" if is_ready else "status-row"
    badge = "READY" if is_ready else "AWAITING"
    st.markdown(
        f"""
        <div class="{row_class}">
            <div>
                <div class="status-text">{status_label}</div>
                <div class="status-meta">{detail}</div>
            </div>
            <div class="status-meta"><strong>{badge}</strong></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_dark(fig: go.Figure, title: str, height: int = 360) -> go.Figure:
    """Apply consistent dark financial layout styling to any Plotly figure."""
    fig.update_layout(
        title={"text": title, "font": {"color": TEXT_COLOR, "size": 15}},
        paper_bgcolor=CARD_BG,
        plot_bgcolor=DARK_BG,
        font={"color": TEXT_COLOR, "size": 12},
        height=height,
        margin={"l": 48, "r": 24, "t": 52, "b": 44},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "xanchor": "right",
            "x": 1,
            "font": {"color": MUTED_COLOR},
        },
        xaxis={
            "gridcolor": GRID_COLOR,
            "zerolinecolor": GRID_COLOR,
            "linecolor": GRID_COLOR,
        },
        yaxis={
            "gridcolor": GRID_COLOR,
            "zerolinecolor": GRID_COLOR,
            "linecolor": GRID_COLOR,
        },
    )
    return fig


def create_placeholder_chart(
    title: str,
    awaiting_message: str,
    chart_type: str = "line",
    x_label: str = "Date",
    y_label: str = "Price (INR)",
    height: int = 360,
) -> go.Figure:
    """Build an honest placeholder Plotly figure with zero synthetic market values."""
    fig = go.Figure()

    if chart_type == "pie":
        fig.add_trace(
            go.Pie(
                labels=[
                    "Positive (Awaiting)",
                    "Negative (Awaiting)",
                    "Neutral (Awaiting)",
                ],
                values=[1, 1, 1],
                hole=0.52,
                textinfo="label",
                hoverinfo="skip",
                marker={
                    "colors": ["#1E3A5F", "#263248", "#1B2838"],
                    "line": {"color": CARD_BG, "width": 2},
                },
                showlegend=True,
            )
        )
        style_plotly_dark(fig, title, height=height)
        fig.update_layout(
            xaxis={"visible": False},
            yaxis={"visible": False},
            annotations=[
                {
                    "text": awaiting_message,
                    "x": 0.5,
                    "y": 0.5,
                    "xref": "paper",
                    "yref": "paper",
                    "showarrow": False,
                    "font": {"color": ACCENT_AMBER, "size": 12},
                    "align": "center",
                }
            ],
        )
        return fig

    if chart_type == "actual_vs_predicted":
        fig.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode="lines",
                name="Actual Price (Awaiting)",
                line={"color": ACCENT_CYAN, "width": 2},
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode="lines",
                name="Predicted Price (Awaiting)",
                line={"color": ACCENT_AMBER, "width": 2, "dash": "dash"},
            )
        )
    elif chart_type == "bar":
        fig.add_trace(
            go.Bar(
                x=[],
                y=[],
                name="Trading Volume (Awaiting)",
                marker_color=ACCENT_CYAN,
            )
        )
    else:
        fig.add_trace(
            go.Scatter(
                x=[],
                y=[],
                mode="lines",
                name="Close Price (Awaiting)",
                line={"color": ACCENT_CYAN, "width": 2},
            )
        )

    style_plotly_dark(fig, title, height=height)
    fig.update_xaxes(title_text=x_label, showticklabels=False)
    fig.update_yaxes(title_text=y_label, showticklabels=False)
    fig.add_annotation(
        text=awaiting_message,
        x=0.5,
        y=0.5,
        xref="paper",
        yref="paper",
        showarrow=False,
        font={"color": MUTED_COLOR, "size": 13},
        bgcolor="#0F172A",
        bordercolor=GRID_COLOR,
        borderwidth=1,
        borderpad=10,
    )
    return fig
