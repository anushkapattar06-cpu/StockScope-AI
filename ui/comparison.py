"""Stock Comparison — real historical returns, volatility, fundamentals & hybrid forecasts."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from risk_prediction import analyze_risk
from services.companies import FEATURED_COMPANIES
from services.database import load_historical_prices
from services.fundamentals import format_money_compact, get_all_cached_fundamentals
from services.gemini_assistant import ask_stockscope_assistant
from services.hybrid_forecasting import get_cached_hybrid_forecast
from ui.charts import _apply_terminal_layout


@st.cache_data(ttl=600, show_spinner=False)
def _compute_comparison_payload(
    selected_syms: tuple[str, ...],
    lookback_days: int,
) -> tuple[dict[str, pd.DataFrame], list[dict[str, str]], list[str], list[float]]:
    funds = get_all_cached_fundamentals()
    histories: dict[str, pd.DataFrame] = {}
    table_rows: list[dict[str, str]] = []
    vol_names: list[str] = []
    vol_vals: list[float] = []

    for sym in selected_syms:
        df = load_historical_prices(sym)
        if df.empty:
            continue
        histories[sym] = df
        tail = df["Close"].tail(lookback_days)
        ret_pct = ((float(tail.iloc[-1]) / float(tail.iloc[0])) - 1.0) * 100.0 if len(tail) > 1 else 0.0
        try:
            r_info = analyze_risk(df["Close"])
            ann_vol = float(r_info["recent_annualized_volatility"]) * 100.0
            risk_lbl = str(r_info["risk_level"])
        except Exception:
            ann_vol = 0.0
            risk_lbl = "N/A"
        vol_names.append(sym)
        vol_vals.append(ann_vol)

        hyb = get_cached_hybrid_forecast(sym, df, horizon_days=10)
        f = funds.get(sym) or {}
        fcur = str(f.get("financial_currency", "INR"))

        table_rows.append(
            {
                "Symbol": sym,
                "Latest Close": f"₹{float(df['Close'].iloc[-1]):,.2f}",
                "Period Return": f"{ret_pct:+.2f}%",
                "20D Volatility": f"{ann_vol:.1f}% ({risk_lbl})",
                "Revenue": f"{format_money_compact(f.get('total_revenue'), fcur)} ({fcur})" if f else "N/A",
                "Rev Growth": f"{f['revenue_growth']*100:+.1f}%" if isinstance(f.get("revenue_growth"), (int, float)) else "N/A",
                "ROE": f"{f['roe']*100:.1f}%" if isinstance(f.get("roe"), (int, float)) else "N/A",
                "D/E": f"{f['debt_to_equity']:.2f}x" if isinstance(f.get("debt_to_equity"), (int, float)) else "N/A",
                "RF (10D)": f"₹{hyb.rf_horizon_final:,.2f}" if hyb.available else "N/A",
                "LSTM (10D)": f"₹{hyb.lstm_horizon_final:,.2f}" if hyb.available else "N/A",
                "Hybrid (10D)": f"₹{hyb.hybrid_horizon_final:,.2f}" if hyb.available else "N/A",
            }
        )
    return histories, table_rows, vol_names, vol_vals


def render_comparison_page() -> None:
    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.2rem;">'
        '<div class="ss-section-title">Stock Comparison</div>'
        '<span class="ss-badge ss-badge-green">Actual Data &amp; Hybrid Forecasts</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Compare Reliance, TCS, Infosys, and Bajaj Finance across returns, volatility, fundamentals, and RF/LSTM/Hybrid forecasts.")

    all_symbols = [c.symbol for c in FEATURED_COMPANIES]
    selected = st.multiselect(
        "Select companies to compare (2–4)",
        options=all_symbols,
        default=all_symbols[:3],
        key="compare_symbols_select",
    )
    if len(selected) < 2:
        st.info("Select at least two companies above to generate a side-by-side comparison.")
        return

    lookback_days = st.select_slider(
        "Historical Return Window",
        options=[60, 120, 252, 504],
        value=252,
        format_func=lambda d: {60: "3M", 120: "6M", 252: "1Y", 504: "2Y"}.get(d, f"{d}D"),
        key="compare_window_slider",
    )

    histories, table_rows, vol_names, vol_vals = _compute_comparison_payload(tuple(selected), int(lookback_days))

    if not histories:
        st.warning("No cached market data available for the selected symbols.")
        return

    # Normalized historical performance chart
    palette = ["#10B981", "#38BDF8", "#F59E0B", "#A78BFA"]
    fig_ret = go.Figure()
    for idx, (sym, df) in enumerate(histories.items()):
        tail = df["Close"].tail(lookback_days)
        norm = (tail / float(tail.iloc[0]) - 1.0) * 100.0
        fig_ret.add_trace(
            go.Scatter(
                x=norm.index,
                y=norm.values,
                mode="lines",
                name=sym,
                line=dict(color=palette[idx % len(palette)], width=2.2),
                hovertemplate=f"{sym}: %{{y:+.2f}}%<extra></extra>",
            )
        )
    _apply_terminal_layout(fig_ret, height=340, title="Normalized Historical Return Comparison (%)")
    fig_ret.update_yaxes(ticksuffix="%")

    # Volatility comparison bar chart
    fig_vol = go.Figure(
        go.Bar(
            x=vol_names,
            y=vol_vals,
            marker=dict(color=[palette[i % len(palette)] for i in range(len(vol_names))]),
            text=[f"{v:.1f}%" for v in vol_vals],
            textposition="auto",
            hovertemplate="%{x}: %{y:.2f}% annualized vol<extra></extra>",
        )
    )
    _apply_terminal_layout(fig_vol, height=340, title="Recent 20D Annualized Volatility (%)", showlegend=False)
    fig_vol.update_yaxes(ticksuffix="%")

    c1, c2 = st.columns([1.45, 1.0], gap="medium")
    with c1:
        st.plotly_chart(fig_ret, width="stretch", theme=None, config={"displaylogo": False})
    with c2:
        st.plotly_chart(fig_vol, width="stretch", theme=None, config={"displaylogo": False})

    st.markdown("**Side-by-Side Comparison Matrix**")
    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

    if st.button("Generate AI Comparison Summary", key="compare_ai_btn", type="primary"):
        with st.spinner("Generating grounded comparison summary..."):
            ctx = {
                "active_page": "Stock Comparison",
                "comparison_table": table_rows,
                "all_fundamentals": {s: funds[s] for s in selected if s in funds},
            }
            reply = ask_stockscope_assistant(
                f"Compare {', '.join(selected)} clearly across returns, volatility, financial health, debt, and 10-day hybrid forecasts. Highlight trade-offs honestly.",
                [],
                ctx,
            )
        st.session_state["compare_ai_summary"] = reply.text
        st.session_state["compare_ai_note"] = f"Source: {reply.mode}" + (f" ({reply.model_used})" if reply.model_used else "")

    if st.session_state.get("compare_ai_summary"):
        st.markdown(
            f'<div class="ss-bento-card highlight" style="margin-top:0.65rem;">'
            f'<div class="ss-card-top"><span class="ss-kpi-label" style="margin:0;">AI Comparison Summary</span>'
            f'<span class="ss-badge ss-badge-green">{st.session_state.get("compare_ai_note", "")}</span></div></div>',
            unsafe_allow_html=True,
        )
        st.markdown(st.session_state["compare_ai_summary"])
