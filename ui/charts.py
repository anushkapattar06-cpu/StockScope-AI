"""Interactive Dark Trading Terminal Plotly chart builders."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from model_training import ForecastResult
from services.portfolio_engine import EvaluatedHolding

_BG_PLOT = "#11161D"
_GRID = "rgba(148, 163, 184, 0.09)"
_ZERO = "rgba(148, 163, 184, 0.22)"
_TEXT = "#CBD5E1"
_TEXT_BRIGHT = "#F1F5F9"
_GREEN = "#10B981"
_RED = "#EF4444"
_CYAN = "#38BDF8"
_AMBER = "#F59E0B"
_MUTED = "#94A3B8"


def _apply_terminal_layout(
    fig: go.Figure,
    *,
    height: int = 420,
    title: str | None = None,
    hovermode: str = "x unified",
    showlegend: bool = True,
) -> go.Figure:
    fig.update_layout(
        height=height,
        title=(
            dict(
                text=title,
                font=dict(size=13, color=_TEXT_BRIGHT, family="Inter, Segoe UI, sans-serif"),
                x=0.0,
                xanchor="left",
            )
            if title
            else None
        ),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor=_BG_PLOT,
        font=dict(color=_TEXT, size=11, family="Inter, Segoe UI, sans-serif"),
        margin=dict(l=56, r=20, t=60 if title else 34, b=46 if showlegend else 28),
        hovermode=hovermode,
        hoverlabel=dict(
            bgcolor="#0F1722",
            bordercolor="#2A394D",
            font=dict(color=_TEXT_BRIGHT, size=11, family="JetBrains Mono, monospace"),
        ),
        showlegend=showlegend,
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.16,
            xanchor="center",
            x=0.5,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11, color=_MUTED),
        ),
        dragmode="zoom",
        transition=dict(duration=420, easing="cubic-in-out"),
    )
    fig.update_xaxes(
        gridcolor=_GRID,
        zerolinecolor=_ZERO,
        showline=True,
        linecolor="rgba(148, 163, 184, 0.16)",
        showspikes=True,
        spikemode="across",
        spikesnap="cursor",
        spikecolor="rgba(148, 163, 184, 0.35)",
        spikethickness=1,
        spikedash="dot",
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor=_GRID,
        zerolinecolor=_ZERO,
        showline=False,
        tickfont=dict(family="JetBrains Mono, monospace", size=10, color=_MUTED),
        automargin=True,
    )
    return fig


def build_price_volume_chart(
    df: pd.DataFrame,
    symbol: str,
    currency: str,
    chart_mode: str = "Candlestick",
    show_sma: bool = True,
) -> go.Figure:
    """Create a two-row interactive OHLC/Area + Volume chart."""
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.04,
        row_heights=[0.74, 0.26],
    )

    if df.empty:
        return _apply_terminal_layout(fig, height=460, title=f"{symbol} — No data in selected range", showlegend=False)

    if chart_mode == "Candlestick":
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name=symbol,
                increasing_line_color=_GREEN,
                increasing_fillcolor="rgba(0, 230, 118, 0.65)",
                decreasing_line_color=_RED,
                decreasing_fillcolor="rgba(255, 77, 109, 0.65)",
            ),
            row=1,
            col=1,
        )
    else:
        is_up = float(df["Close"].iloc[-1]) >= float(df["Close"].iloc[0])
        line_color = _GREEN if is_up else _RED
        fill_color = "rgba(0, 230, 118, 0.10)" if is_up else "rgba(255, 77, 109, 0.10)"
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["Close"],
                mode="lines",
                name="Close",
                line=dict(color=line_color, width=2.2),
                fill="tozeroy",
                fillcolor=fill_color,
                hovertemplate=f"Close: {currency}%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    if show_sma and "SMA_20" in df.columns and df["SMA_20"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["SMA_20"],
                mode="lines",
                name="SMA 20",
                line=dict(color=_CYAN, width=1.4),
                hovertemplate=f"SMA 20: {currency}%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )
    if show_sma and "SMA_50" in df.columns and df["SMA_50"].notna().any():
        fig.add_trace(
            go.Scatter(
                x=df.index,
                y=df["SMA_50"],
                mode="lines",
                name="SMA 50",
                line=dict(color=_AMBER, width=1.4),
                hovertemplate=f"SMA 50: {currency}%{{y:,.2f}}<extra></extra>",
            ),
            row=1,
            col=1,
        )

    vol_colors = [
        "rgba(0, 230, 118, 0.52)" if c >= o else "rgba(255, 77, 109, 0.52)"
        for o, c in zip(df["Open"], df["Close"])
    ]
    fig.add_trace(
        go.Bar(
            x=df.index,
            y=df["Volume"],
            name="Volume",
            marker_color=vol_colors,
            hovertemplate="Vol: %{y:,.0f}<extra></extra>",
        ),
        row=2,
        col=1,
    )

    _apply_terminal_layout(fig, height=460, showlegend=True)
    fig.update_layout(xaxis_rangeslider_visible=False)
    fig.update_yaxes(title_text=f"Price ({currency})", row=1, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1)
    return fig


def build_technical_overlay_chart(features: pd.DataFrame, currency: str) -> go.Figure:
    """Plot Close with Bollinger Bands, SMA 20/50, and EMA 20."""
    fig = go.Figure()
    if "BB_Upper" in features.columns and "BB_Lower" in features.columns:
        fig.add_trace(
            go.Scatter(
                x=features.index,
                y=features["BB_Upper"],
                mode="lines",
                name="BB Upper",
                line=dict(color="rgba(148, 163, 184, 0.45)", width=1, dash="dot"),
                hovertemplate=f"BB Upper: {currency}%{{y:,.2f}}<extra></extra>",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=features.index,
                y=features["BB_Lower"],
                mode="lines",
                name="BB Lower",
                line=dict(color="rgba(148, 163, 184, 0.45)", width=1, dash="dot"),
                fill="tonexty",
                fillcolor="rgba(56, 189, 248, 0.05)",
                hovertemplate=f"BB Lower: {currency}%{{y:,.2f}}<extra></extra>",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=features.index,
            y=features["Close"],
            mode="lines",
            name="Close",
            line=dict(color=_TEXT_BRIGHT, width=2.0),
            hovertemplate=f"Close: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    for col_name, label, color in (
        ("EMA_20", "EMA 20", _GREEN),
        ("SMA_20", "SMA 20", _CYAN),
        ("SMA_50", "SMA 50", _AMBER),
    ):
        if col_name in features.columns and features[col_name].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=features.index,
                    y=features[col_name],
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=1.4),
                    hovertemplate=f"{label}: {currency}%{{y:,.2f}}<extra></extra>",
                )
            )
    return _apply_terminal_layout(fig, height=340, title="Price Trend & Bollinger Channels")


def build_rsi_chart(features: pd.DataFrame) -> go.Figure:
    """Plot 14-session RSI with 30/70 reference guides."""
    fig = go.Figure()
    fig.add_hrect(y0=30, y1=70, fillcolor="rgba(56, 189, 248, 0.04)", line_width=0)
    fig.add_hline(y=70, line_dash="dash", line_color="rgba(255, 77, 109, 0.55)", line_width=1)
    fig.add_hline(y=30, line_dash="dash", line_color="rgba(0, 230, 118, 0.55)", line_width=1)
    fig.add_trace(
        go.Scatter(
            x=features.index,
            y=features["RSI_14"],
            mode="lines",
            name="RSI (14)",
            line=dict(color=_CYAN, width=1.9),
            hovertemplate="RSI-14: %{y:.2f}<extra></extra>",
        )
    )
    _apply_terminal_layout(fig, height=250, title="RSI (14) Momentum Oscillator", showlegend=False)
    fig.update_yaxes(range=[0, 100])
    return fig


def build_macd_chart(features: pd.DataFrame) -> go.Figure:
    """Plot MACD line, Signal line, and Histogram."""
    fig = go.Figure()
    hist = features["MACD"] - features["MACD_Signal"]
    hist_colors = [
        "rgba(0, 230, 118, 0.55)" if pd.notna(v) and v >= 0 else "rgba(255, 77, 109, 0.55)"
        for v in hist
    ]
    fig.add_trace(
        go.Bar(
            x=features.index,
            y=hist,
            name="Histogram",
            marker_color=hist_colors,
            hovertemplate="Hist: %{y:+.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=features.index,
            y=features["MACD"],
            mode="lines",
            name="MACD",
            line=dict(color=_GREEN, width=1.8),
            hovertemplate="MACD: %{y:+.3f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=features.index,
            y=features["MACD_Signal"],
            mode="lines",
            name="Signal",
            line=dict(color=_AMBER, width=1.5),
            hovertemplate="Signal: %{y:+.3f}<extra></extra>",
        )
    )
    return _apply_terminal_layout(fig, height=250, title="MACD & Signal Line")


def build_lstm_holdout_chart(result: ForecastResult, currency: str) -> go.Figure:
    """Plot held-out actual vs. LSTM predicted prices."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=result.test_dates,
            y=result.actual,
            mode="lines",
            name="Actual Close",
            line=dict(color=_TEXT_BRIGHT, width=2.0),
            hovertemplate=f"Actual: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=result.test_dates,
            y=result.predicted,
            mode="lines",
            name="LSTM Held-out Prediction",
            line=dict(color=_GREEN, width=2.0, dash="dot"),
            hovertemplate=f"Predicted: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    return _apply_terminal_layout(
        fig,
        height=310,
        title="Held-Out Test Period: Actual vs. LSTM Forecast",
    )


def build_lstm_projection_chart(
    stock_data: pd.DataFrame,
    result: ForecastResult,
    currency: str,
) -> go.Figure:
    """Plot recent 90 trading sessions alongside the recursive future forecast."""
    history = stock_data["Close"].tail(90)
    fig = go.Figure()
    if history.empty:
        return _apply_terminal_layout(fig, height=310, title="Forward Recursive LSTM Trajectory", showlegend=False)
    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history.values,
            mode="lines",
            name="Recent Close (90D)",
            line=dict(color=_CYAN, width=2.0),
            hovertemplate=f"Close: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    # Connect last observed close smoothly to first forecast point.
    bridge_x = [history.index[-1]] + list(result.future_dates)
    bridge_y = [float(history.iloc[-1])] + [float(v) for v in result.future_prices]
    fig.add_trace(
        go.Scatter(
            x=bridge_x,
            y=bridge_y,
            mode="lines+markers",
            name=f"LSTM Projection ({len(result.future_prices)}B)",
            line=dict(color=_GREEN, width=2.2, dash="dash"),
            marker=dict(size=4, color=_GREEN),
            hovertemplate=f"Projected: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    return _apply_terminal_layout(
        fig,
        height=310,
        title="Forward Recursive LSTM Trajectory",
    )


def build_drawdown_chart(close: pd.Series) -> go.Figure:
    """Plot historical drawdown from running peak."""
    drawdowns = (close / close.cummax() - 1.0) * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=drawdowns.index,
            y=drawdowns.values,
            mode="lines",
            name="Drawdown",
            line=dict(color=_RED, width=1.8),
            fill="tozeroy",
            fillcolor="rgba(255, 77, 109, 0.16)",
            hovertemplate="Drawdown: %{y:.2f}%<extra></extra>",
        )
    )
    _apply_terminal_layout(fig, height=260, title="Historical Drawdown from Peak (%)", showlegend=False)
    fig.update_yaxes(ticksuffix="%")
    return fig


def build_return_histogram(features: pd.DataFrame) -> go.Figure:
    """Plot daily return percentage histogram."""
    returns = features["Daily_Return"].dropna() * 100.0
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=returns,
            nbinsx=40,
            name="Daily Return %",
            marker=dict(
                color="rgba(56, 189, 248, 0.65)",
                line=dict(color="rgba(248, 250, 252, 0.25)", width=0.6),
            ),
            hovertemplate="Return bin: %{x:.2f}%<br>Sessions: %{y}<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_dash="dot", line_color="rgba(248, 250, 252, 0.35)")
    _apply_terminal_layout(
        fig,
        height=260,
        title="Daily Return Distribution (%)",
        hovermode="closest",
        showlegend=False,
    )
    return fig


def build_confusion_matrix_heatmap(
    matrix: np.ndarray,
    categories: tuple[str, ...],
) -> go.Figure:
    """Plot walk-forward risk classification confusion matrix."""
    fig = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=list(categories),
            y=list(categories),
            colorscale=[[0, "#0C1016"], [0.5, "#114B46"], [1, "#00E676"]],
            text=matrix,
            texttemplate="%{text}",
            textfont=dict(color=_TEXT_BRIGHT, size=13, family="JetBrains Mono, monospace"),
            hovertemplate="Observed %{y}<br>Predicted %{x}<br>Sessions: %{z:,}<extra></extra>",
            showscale=False,
        )
    )
    _apply_terminal_layout(
        fig,
        height=265,
        title="Walk-Forward Risk Confusion Matrix",
        hovermode="closest",
        showlegend=False,
    )
    fig.update_xaxes(title_text="Predicted Band", showspikes=False)
    fig.update_yaxes(title_text="Observed Band", autorange="reversed")
    return fig


def build_feature_importance_chart(
    top_features: Sequence[tuple[str, float]],
    title: str,
) -> go.Figure:
    """Plot top feature importances from tree-based models."""
    ordered = sorted(top_features, key=lambda item: item[1])
    names = [item[0] for item in ordered]
    scores = [item[1] * 100.0 for item in ordered]
    fig = go.Figure(
        go.Bar(
            x=scores,
            y=names,
            orientation="h",
            marker=dict(color="rgba(0, 230, 118, 0.72)"),
            hovertemplate="%{y}: %{x:.2f}% importance<extra></extra>",
        )
    )
    _apply_terminal_layout(fig, height=240, title=title, hovermode="y", showlegend=False)
    fig.update_xaxes(title_text="Importance (%)", showspikes=False)
    return fig


def build_portfolio_allocation_chart(holdings: Sequence[EvaluatedHolding]) -> go.Figure:
    """Plot portfolio allocation donut chart."""
    labels = [f"{h.symbol}" for h in holdings]
    values = [h.current_value for h in holdings]
    palette = ["#00E676", "#38BDF8", "#F59E0B", "#A78BFA", "#FF4D6D", "#2DD4BF"]
    colors = [palette[idx % len(palette)] for idx in range(len(labels))]
    fig = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.58,
                marker=dict(colors=colors, line=dict(color="#06080B", width=2)),
                textinfo="label+percent",
                textfont=dict(color=_TEXT_BRIGHT, size=11, family="JetBrains Mono, monospace"),
                hovertemplate="%{label}<br>Value: %{value:,.2f}<br>Weight: %{percent}<extra></extra>",
            )
        ]
    )
    return _apply_terminal_layout(
        fig,
        height=300,
        title="Portfolio Value Allocation",
        hovermode="closest",
        showlegend=False,
    )


def build_hybrid_forecast_chart(
    stock_data: pd.DataFrame,
    future_dates: Sequence[str],
    rf_series: Sequence[float],
    lstm_series: Sequence[float],
    hybrid_series: Sequence[float],
    currency: str,
) -> go.Figure:
    """Plot recent 90 actual sessions followed by RF, LSTM, and Final Hybrid projections."""
    history = stock_data["Close"].tail(90)
    fig = go.Figure()
    if history.empty:
        return _apply_terminal_layout(fig, height=370, title="Hybrid Forecast Trajectory", showlegend=False)

    last_x = pd.Timestamp(history.index[-1])
    last_y = float(history.iloc[-1])
    fig.add_trace(
        go.Scatter(
            x=history.index,
            y=history.values,
            mode="lines",
            name="Actual Close (90D)",
            line=dict(color=_TEXT_BRIGHT, width=2.2),
            hovertemplate=f"Actual: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    future_ts = [pd.Timestamp(d) for d in future_dates]
    bx = [last_x] + future_ts
    for label, vals, color, dash, width in (
        ("Random Forest", rf_series, _CYAN, "dot", 1.7),
        ("LSTM", lstm_series, _AMBER, "dot", 1.7),
        ("Final Hybrid", hybrid_series, _GREEN, "dash", 2.6),
    ):
        fig.add_trace(
            go.Scatter(
                x=bx,
                y=[last_y] + [float(v) for v in vals],
                mode="lines+markers",
                name=label,
                line=dict(color=color, width=width, dash=dash),
                marker=dict(size=4 if label == "Final Hybrid" else 3, color=color),
                hovertemplate=f"{label}: {currency}%{{y:,.2f}}<extra></extra>",
            )
        )
    return _apply_terminal_layout(
        fig,
        height=370,
        title="Actual History vs. Random Forest, LSTM & Final Hybrid Forecast",
    )


def build_hybrid_holdout_chart(
    test_dates: Sequence[str],
    actual: Sequence[float],
    rf_preds: Sequence[float],
    lstm_preds: Sequence[float],
    hybrid_preds: Sequence[float],
    currency: str,
) -> go.Figure:
    """Plot untouched chronological test-set Actual vs RF, LSTM, and Hybrid."""
    fig = go.Figure()
    dt_index = [pd.Timestamp(d) for d in test_dates]
    fig.add_trace(
        go.Scatter(
            x=dt_index,
            y=actual,
            mode="lines",
            name="Actual Close",
            line=dict(color=_TEXT_BRIGHT, width=2.1),
            hovertemplate=f"Actual: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dt_index,
            y=rf_preds,
            mode="lines",
            name="Random Forest",
            line=dict(color=_CYAN, width=1.4, dash="dot"),
            hovertemplate=f"RF: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dt_index,
            y=lstm_preds,
            mode="lines",
            name="LSTM",
            line=dict(color=_AMBER, width=1.4, dash="dot"),
            hovertemplate=f"LSTM: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=dt_index,
            y=hybrid_preds,
            mode="lines",
            name="Final Hybrid",
            line=dict(color=_GREEN, width=2.0),
            hovertemplate=f"Hybrid: {currency}%{{y:,.2f}}<extra></extra>",
        )
    )
    return _apply_terminal_layout(
        fig,
        height=310,
        title="Untouched Test Period: Actual vs. Model Predictions",
    )


def build_ensemble_weights_chart(rf_weight: float, lstm_weight: float) -> go.Figure:
    """Horizontal bar showing validation-derived ensemble weights."""
    fig = go.Figure(
        go.Bar(
            x=[rf_weight * 100.0, lstm_weight * 100.0],
            y=["Random Forest", "LSTM"],
            orientation="h",
            marker=dict(color=[_CYAN, _GREEN]),
            text=[f"{rf_weight * 100:.1f}%", f"{lstm_weight * 100:.1f}%"],
            textposition="auto",
            textfont=dict(color="#04120A", size=12, family="JetBrains Mono, monospace"),
            hovertemplate="%{y}: %{x:.1f}% weight<extra></extra>",
        )
    )
    _apply_terminal_layout(
        fig,
        height=175,
        title="Validation-Based Ensemble Weights",
        hovermode="y",
        showlegend=False,
    )
    fig.update_xaxes(range=[0, 100], ticksuffix="%", showspikes=False)
    return fig

