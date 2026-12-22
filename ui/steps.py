"""Beginner-friendly 8-step guided StockScope journey with Bento dark UI."""

from __future__ import annotations

from datetime import date, timedelta
from html import escape as html_escape
from typing import Any

import pandas as pd
import streamlit as st

from services.analysis_pipeline import (
    TIMEFRAME_OPTIONS,
    BaseMarketStage,
    compute_quote_snapshot,
    load_cached_market_data,
    slice_timeframe,
)
from services.companies import (
    FEATURED_COMPANIES,
    get_company_profile,
    resolve_company_query,
    search_suggestions,
)
from services.database import (
    get_recent_analyses,
    load_historical_prices,
    load_portfolio_state,
    save_forecast_and_recommendation,
    save_historical_prices,
)
from services.fundamentals import format_money_compact, get_cached_fundamentals
from services.xai_explainer import (
    METRIC_GUIDE,
    PAGE_GUIDES,
    explain_recommendation_evidence,
    get_real_rf_feature_importances,
)
from services.hybrid_forecasting import (
    HybridForecastOutput,
    get_cached_hybrid_forecast,
    has_trained_hybrid_models,
    run_company_hybrid_forecast,
)
from feature_extraction import add_technical_indicators
from risk_prediction import analyze_risk
from ui.hero_showcase import render_public_hero_showcase
from ui.theme import render_animated_kpi_card
from ui.charts import (
    build_drawdown_chart,
    build_ensemble_weights_chart,
    build_hybrid_forecast_chart,
    build_hybrid_holdout_chart,
    build_macd_chart,
    build_price_volume_chart,
    build_return_histogram,
    build_rsi_chart,
)

STEPS: tuple[tuple[str, str], ...] = (
    ("home", "Home"),
    ("select", "Explore Stocks"),
    ("portfolio", "My Portfolio"),
    ("overview", "Stock Analysis"),
    ("forecast", "AI Insights"),
    ("recommend", "Recommendations"),
    ("profile", "Profile"),
)

_COMPANY_DESCRIPTIONS: dict[str, str] = {
    "RELIANCE.NS": "India's largest conglomerate spanning Jio telecom, retail stores, and energy refining.",
    "TCS.NS": "Global IT services, cloud, and consulting leader backed by the Tata Group.",
    "INFY.NS": "Leading Indian technology company focused on digital transformation and enterprise software.",
    "BAJFINANCE.NS": "Major Indian consumer lending, digital payments, and financial services company.",
}


def _fmt_vol(volume: float) -> str:
    if volume >= 1_000_000_000:
        return f"{volume / 1_000_000_000:.2f}B"
    if volume >= 1_000_000:
        return f"{volume / 1_000_000:.2f}M"
    if volume >= 1_000:
        return f"{volume / 1_000:.1f}K"
    return f"{volume:,.0f}"


def _build_beginner_recommendation(
    latest_close: float,
    hybrid: HybridForecastOutput,
    risk_info: dict[str, float | str] | None,
    latest_features: pd.Series,
) -> dict[str, Any]:
    """Generate transparent BUY/HOLD/SELL decision support from hybrid forecast + risk."""
    if not hybrid.available:
        return {
            "available": False,
            "recommendation": "UNAVAILABLE",
            "reference_price": latest_close,
            "predicted_price": None,
            "expected_change_pct": None,
            "risk_level": str(risk_info["risk_level"]) if risk_info else "Unavailable",
            "explanation": hybrid.reason,
            "reasons": [],
        }

    predicted = float(hybrid.hybrid_horizon_final)
    exp_pct = (predicted / latest_close - 1.0) * 100.0 if latest_close > 0 else 0.0
    risk_level = str(risk_info["risk_level"]) if risk_info else "Moderate"
    reasons: list[str] = []
    score = 0

    if exp_pct >= 2.0:
        score += 2
        reasons.append(
            f"The hybrid RF + LSTM ensemble projects {exp_pct:+.2f}% upside over the next {hybrid.horizon_days} business days."
        )
    elif exp_pct >= 0.5:
        score += 1
        reasons.append(
            f"The hybrid ensemble expects a modest {exp_pct:+.2f}% rise over {hybrid.horizon_days} business days."
        )
    elif exp_pct <= -2.0:
        score -= 2
        reasons.append(
            f"The hybrid ensemble projects a {exp_pct:+.2f}% decline over the next {hybrid.horizon_days} business days."
        )
    elif exp_pct <= -0.5:
        score -= 1
        reasons.append(
            f"The hybrid ensemble expects a slight {exp_pct:+.2f}% pullback over {hybrid.horizon_days} business days."
        )
    else:
        reasons.append(
            f"The hybrid forecast stays nearly flat ({exp_pct:+.2f}%) relative to the latest closing price."
        )

    rsi_val = latest_features.get("RSI_14")
    if pd.notna(rsi_val):
        rv = float(rsi_val)
        if rv < 30:
            score += 1
            reasons.append(f"RSI-14 is {rv:.1f} (oversold zone below 30), suggesting selling pressure may be cooling.")
        elif rv > 70:
            score -= 1
            reasons.append(f"RSI-14 is {rv:.1f} (overbought zone above 70), suggesting caution after a strong run.")
        else:
            reasons.append(f"RSI-14 is {rv:.1f} (neutral 30–70 zone).")

    macd_val = latest_features.get("MACD")
    macd_sig = latest_features.get("MACD_Signal")
    if pd.notna(macd_val) and pd.notna(macd_sig):
        if float(macd_val) > float(macd_sig):
            score += 1
            reasons.append("Short-term momentum (MACD) is above its signal line.")
        else:
            score -= 1
            reasons.append("Short-term momentum (MACD) is below its signal line.")

    if risk_level == "Higher" and score >= 2:
        rec = "HOLD"
        reasons.append(
            "Downgraded from BUY to HOLD because recent volatility is classified as Higher (≥40% annualized)."
        )
    elif score >= 2:
        rec = "BUY"
    elif score <= -2:
        rec = "SELL"
    else:
        rec = "HOLD"

    explanation = " ".join(reasons)
    return {
        "available": True,
        "recommendation": rec,
        "reference_price": latest_close,
        "predicted_price": predicted,
        "expected_change_pct": exp_pct,
        "risk_level": risk_level,
        "explanation": explanation,
        "reasons": reasons,
    }


@st.cache_data(ttl=600, show_spinner=False)
def _load_market_history_resilient(symbol: str, start_date: date, end_date: date) -> tuple[pd.DataFrame, str]:
    """Use fresh SQLite cache immediately when current; otherwise fetch Yahoo Finance with cached fallback."""
    saved_df = load_historical_prices(symbol)
    if not saved_df.empty:
        last_dt = pd.Timestamp(saved_df.index[-1]).date()
        # Treat SQLite as fresh if it already covers yesterday/today (or Friday on weekends)
        fresh_cutoff = end_date - timedelta(days=3 if end_date.weekday() >= 5 or end_date.weekday() == 0 else 1)
        if last_dt >= fresh_cutoff:
            return saved_df, "Local SQLite cache (up to latest session)"

    try:
        stock_data = load_cached_market_data(symbol, start_date, end_date)
        try:
            save_historical_prices(symbol, stock_data)
        except Exception:
            pass
        return stock_data, "Yahoo Finance (adjusted daily close)"
    except Exception as fetch_exc:
        if not saved_df.empty:
            return saved_df, "Local SQLite cache (offline fallback)"
        raise RuntimeError(
            f"Could not fetch data for {symbol} and no cached history exists in SQLite. "
            f"Details: {fetch_exc}"
        ) from fetch_exc


@st.cache_data(ttl=1800, show_spinner=False)
def _compute_company_bundle_cached(
    symbol: str,
    horizon_days: int,
    cache_day: str,
) -> dict[str, Any]:
    """Compute and cache market data, indicators, risk, RF+LSTM hybrid forecast, and signal."""
    profile = get_company_profile(symbol)
    today = date.today()
    start_date = today - timedelta(days=5 * 365)
    stock_data, data_source = _load_market_history_resilient(profile.symbol, start_date, today)

    features = add_technical_indicators(stock_data)
    quote = compute_quote_snapshot(profile.symbol, stock_data, profile=profile)
    try:
        risk_info: dict[str, float | str] | None = analyze_risk(stock_data["Close"])
    except ValueError:
        risk_info = None

    hybrid = get_cached_hybrid_forecast(profile.symbol, stock_data, horizon_days=horizon_days)
    rec = _build_beginner_recommendation(quote.latest_close, hybrid, risk_info, features.iloc[-1])

    latest_feat = features.iloc[-1]
    first_close = float(stock_data["Close"].iloc[0])
    total_ret_pct = ((quote.latest_close / first_close) - 1.0) * 100.0 if first_close else 0.0
    span_years = max(
        (pd.Timestamp(stock_data.index[-1]) - pd.Timestamp(stock_data.index[0])).days / 365.25,
        1e-6,
    )
    cagr_pct = (((quote.latest_close / first_close) ** (1.0 / span_years)) - 1.0) * 100.0 if first_close > 0 else 0.0

    terminal_ctx = {
        "active_stock": {
            "symbol": quote.symbol,
            "name": quote.company_name,
            "currency": quote.currency,
            "as_of_date": str(quote.as_of_date),
            "history_start_date": str(pd.Timestamp(stock_data.index[0]).date()),
            "history_end_date": str(quote.as_of_date),
            "session_count": quote.session_count,
            "period_low": round(quote.period_low, 2),
            "period_high": round(quote.period_high, 2),
            "first_close": round(first_close, 2),
            "total_return_pct": round(total_ret_pct, 2),
            "annualized_return_pct": round(cagr_pct, 2),
            "data_source": data_source,
            "latest_close": round(quote.latest_close, 2),
            "day_change_pct": round(quote.day_change_pct, 2),
            "volume": quote.volume,
        },
        "indicators": {
            "rsi_14": float(latest_feat["RSI_14"]) if pd.notna(latest_feat.get("RSI_14")) else None,
            "macd": float(latest_feat["MACD"]) if pd.notna(latest_feat.get("MACD")) else None,
            "macd_signal": float(latest_feat["MACD_Signal"]) if pd.notna(latest_feat.get("MACD_Signal")) else None,
            "sma_20": float(latest_feat["SMA_20"]) if pd.notna(latest_feat.get("SMA_20")) else None,
            "sma_50": float(latest_feat["SMA_50"]) if pd.notna(latest_feat.get("SMA_50")) else None,
        },
        "risk": risk_info or {},
        "hybrid_forecast": {
            "available": hybrid.available,
            "horizon_days": hybrid.horizon_days,
            "rf_next_day": round(hybrid.rf_next_day, 2) if hybrid.available else None,
            "lstm_next_day": round(hybrid.lstm_next_day, 2) if hybrid.available else None,
            "hybrid_next_day": round(hybrid.hybrid_next_day, 2) if hybrid.available else None,
            "rf_horizon_final": round(hybrid.rf_horizon_final, 2) if hybrid.available else None,
            "lstm_horizon_final": round(hybrid.lstm_horizon_final, 2) if hybrid.available else None,
            "hybrid_horizon_final": round(hybrid.hybrid_horizon_final, 2) if hybrid.available else None,
            "rf_weight": round(hybrid.rf_weight, 4) if hybrid.available else None,
            "lstm_weight": round(hybrid.lstm_weight, 4) if hybrid.available else None,
            "rf_metrics": hybrid.rf_metrics,
            "lstm_metrics": hybrid.lstm_metrics,
            "hybrid_metrics": hybrid.hybrid_metrics,
            "hybrid_beats_both": hybrid.hybrid_beats_both,
        },
        "recommendation": rec,
    }

    return {
        "profile": profile,
        "stock_data": stock_data,
        "features": features,
        "quote": quote,
        "risk": risk_info,
        "hybrid": hybrid,
        "recommendation": rec,
        "data_source": data_source,
        "_terminal_ctx": terminal_ctx,
    }


def load_company_bundle(symbol: str, horizon_days: int = 10) -> dict[str, Any]:
    """Load cached market data, indicators, risk, hybrid forecast, and signal for instant page switching."""
    bundle = _compute_company_bundle_cached(symbol, int(horizon_days), date.today().isoformat())
    ctx = dict(bundle["_terminal_ctx"])
    ctx["active_page"] = st.session_state.get("active_step_label", "Stock Analysis")
    st.session_state["terminal_context"] = ctx
    return bundle


def render_step_strip(active_step: str) -> str | None:
    """Render clean, unnumbered 7-item navigation bar."""
    target = None
    cols = st.columns([0.75, 1.25, 1.15, 1.25, 1.05, 1.45, 0.85], gap="small")
    for col, (key, label) in zip(cols, STEPS):
        with col:
            btn_type = "primary" if active_step == key else "secondary"
            if st.button(label, key=f"step_nav_{key}", type=btn_type, width="stretch"):
                target = key
    return target


def render_step_footer(prev_step: tuple[str, str] | None, next_step: tuple[str, str] | None) -> str | None:
    """Render clean Back / Next navigation buttons at bottom of a step."""
    st.markdown("<div style='height:0.6rem;'></div>", unsafe_allow_html=True)
    left, spacer, right = st.columns([1.3, 2.2, 1.3])
    clicked = None
    with left:
        if prev_step and st.button(f"← {prev_step[1]}", key=f"footer_prev_{prev_step[0]}", type="secondary", width="stretch"):
            clicked = prev_step[0]
    with right:
        if next_step and st.button(f"{next_step[1]} →", key=f"footer_next_{next_step[0]}", type="primary", width="stretch"):
            clicked = next_step[0]
    return clicked


@st.cache_data(ttl=600, show_spinner=False)
def _latest_quote_from_db(symbol: str) -> tuple[float | None, float | None, str]:
    """Read real latest close, 1D pct change, and date from SQLite."""
    try:
        df = load_historical_prices(symbol)
        if df.empty:
            return None, None, "N/A"
        last_close = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else last_close
        pct = ((last_close / prev_close) - 1.0) * 100.0 if prev_close else 0.0
        dt = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d")
        return last_close, pct, dt
    except Exception:
        return None, None, "N/A"


def _is_beginner_mode() -> bool:
    return str(st.session_state.get("experience_mode", "Beginner")) == "Beginner"


def _render_metric_guide(metric_names: list[str], title: str = "How to understand these metrics") -> None:
    """Render plain-English metric explanations with practical examples."""
    with st.expander(title, expanded=False):
        for name in metric_names:
            info = METRIC_GUIDE.get(name)
            if not info:
                continue
            st.markdown(
                f"**{name}:** {info['meaning']}  \n"
                f"*Example:* {info['example']}"
            )


def render_step_home() -> tuple[str | None, bool]:
    """Home page: interactive animated hero (real SQLite chart), 4 animated KPIs, insights & portfolio."""
    user = st.session_state.get("current_user")
    greeting = f"Welcome back, {user['username']}" if user else "Welcome to StockScope"
    hero_sym = str(st.session_state.get("active_ticker") or "RELIANCE.NS")
    try:
        hero_df = load_historical_prices(hero_sym)
    except Exception:
        hero_df = None
    render_public_hero_showcase(greeting=greeting, symbol=hero_sym, ohlcv_df=hero_df, height=318)

    c1, c2, c3, _ = st.columns([1.05, 1.05, 1.1, 1.6], gap="small")
    next_step = None
    open_chat = False
    with c1:
        if st.button("Explore Stocks →", key="home_start_btn", type="primary", width="stretch"):
            next_step = "select"
    with c2:
        if st.button("My Portfolio", key="home_portfolio_btn", type="secondary", width="stretch"):
            next_step = "portfolio"
    with c3:
        if st.button("✦ Ask StockScope AI", key="home_open_ai_btn", type="secondary", width="stretch"):
            open_chat = True

    # Real Market Overview (4 Supported Companies from SQLite)
    st.markdown(
        '<div class="ss-section-header" style="margin-top:1.1rem;">'
        '<div class="ss-section-title">Market Overview</div>'
        '<span class="ss-badge ss-badge-muted">Latest Available NSE Close</span>'
        '</div>',
        unsafe_allow_html=True,
    )
    q_cols = st.columns(4, gap="small")
    for idx_c, (col, c) in enumerate(zip(q_cols, FEATURED_COMPANIES)):
        price, pct, dt = _latest_quote_from_db(c.symbol)
        pct_str = f"{pct:+.2f}%" if pct is not None else "—"
        tone = "pos" if (pct or 0.0) >= 0 else "neg"
        with col:
            if price is not None:
                render_animated_kpi_card(
                    c.symbol,
                    price,
                    prefix=c.currency,
                    decimals=2,
                    badge=pct_str,
                    tone=tone,
                    sub_text=f"{c.name} · {dt}",
                    delay_ms=idx_c * 90,
                    height=134,
                )
            else:
                st.markdown(
                    f'<div class="ss-bento-card ss-delay-{idx_c}" style="margin-bottom:0.4rem;">'
                    f'<div class="ss-card-top"><span class="ss-ticker-badge">{html_escape(c.symbol)}</span>'
                    f'<span class="ss-kpi-val {tone}" style="font-size:0.82rem;">{pct_str}</span></div>'
                    f'<div class="ss-company-name" style="font-size:0.93rem;">{html_escape(c.name)}</div>'
                    f'<div class="ss-quote-price" style="font-size:1.25rem; margin-top:0.25rem;">N/A</div>'
                    f'<div class="ss-kpi-sub">As of {html_escape(dt)}</div></div>',
                    unsafe_allow_html=True,
                )
            if st.button(f"Open {c.symbol.removesuffix('.NS')}", key=f"home_open_{c.symbol}", type="secondary", width="stretch"):
                st.session_state["active_ticker"] = c.symbol
                next_step = "overview"

    # Bento Row: Recent AI Insights + Portfolio Summary
    try:
        recent = get_recent_analyses(limit=3)
    except Exception:
        recent = []
    try:
        budget, risk_pref, holdings = load_portfolio_state()
    except Exception:
        budget, risk_pref, holdings = 250000.0, "Moderate", []

    total_invested = sum(float(h["shares"]) * float(h["purchase_price"]) for h in holdings)
    total_current = 0.0
    for h in holdings:
        lp, _, _ = _latest_quote_from_db(str(h["symbol"]))
        total_current += float(h["shares"]) * (lp if lp is not None else float(h["purchase_price"]))
    pnl = total_current - total_invested
    pnl_pct = (pnl / total_invested * 100.0) if total_invested > 0 else 0.0
    pnl_tone = "pos" if pnl >= 0 else "neg"

    if recent:
        ai_rows_html = "".join(
            f'<div style="display:flex; justify-content:space-between; align-items:center; padding:0.42rem 0; border-bottom:1px solid rgba(148,163,184,0.1);">'
            f'<span style="color:#252525; font-size:0.86rem; font-weight:600;">{html_escape(str(r["symbol"]))}'
            f'<span style="color:#77736B; font-weight:400;"> · {html_escape(str(r["as_of_date"]))}</span></span>'
            f'<span style="font-family:var(--ss-mono); font-size:0.8rem; color:#9E7D34;">'
            f'{html_escape(str(r["recommendation"] or "N/A"))} · ₹{float(r["hybrid_pred"]):,.2f}</span>'
            f'</div>'
            for r in recent
        )
    else:
        ai_rows_html = '<div class="ss-company-sector">Run a company analysis to save AI forecasts here.</div>'

    st.markdown(
        f'<div class="ss-bento-grid-2">'
        f'<div class="ss-bento-card">'
        f'<div class="ss-card-top"><span class="ss-kpi-label" style="margin:0;">Recent AI Insights</span>'
        f'<span class="ss-badge ss-badge-green">SQLite History</span></div>'
        f'{ai_rows_html}'
        f'</div>'
        f'<div class="ss-bento-card highlight">'
        f'<div class="ss-card-top"><span class="ss-kpi-label" style="margin:0;">Portfolio Summary</span>'
        f'<span class="ss-badge ss-badge-muted">{html_escape(risk_pref)}</span></div>'
        f'<div class="ss-quote-price" style="font-size:1.35rem; margin-top:0.25rem;">₹{total_current:,.2f}</div>'
        f'<div class="ss-kpi-val {pnl_tone}" style="font-size:0.88rem; margin-top:0.2rem;">'
        f'₹{pnl:+,.2f} ({pnl_pct:+.2f}%)</div>'
        f'<div class="ss-kpi-sub" style="margin-top:0.35rem;">'
        f'{len(holdings)} holding(s) · Invested ₹{total_invested:,.2f} · Budget ₹{budget:,.2f}'
        f'</div>'
        f'</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    if _is_beginner_mode():
        with st.expander("First-Time Investor Guide — How StockScope Works", expanded=False):
            st.markdown(
                "StockScope helps you understand stock prices, AI forecasts, and risks in plain English—"
                "without assuming prior investing experience."
            )
            g_cols = st.columns(2, gap="small")
            for idx, key in enumerate(["home", "select", "portfolio", "overview", "forecast", "recommend", "profile"]):
                g = PAGE_GUIDES[key]
                with g_cols[idx % 2]:
                    st.markdown(f"**{g['title']}:** {g['purpose']}")

    return next_step, open_chat


def render_step_select_company() -> str | None:
    """Step 2: Search & pick one of the supported companies."""
    st.markdown(
        """
        <div class="ss-section-header" style="margin-top:0.2rem;">
          <div class="ss-section-title">Explore Stocks</div>
          <span class="ss-badge ss-badge-green">4 Trained Companies</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption("Search by company name or ticker symbol, or select any card below to open its analysis.")

    s_col, f_col, b_col = st.columns([3.0, 1.4, 0.9], vertical_alignment="bottom")
    with s_col:
        query = st.text_input(
            "Search company",
            key="step_company_search",
            placeholder="Try Reliance, TCS, Infosys, or Bajaj Finance...",
            label_visibility="collapsed",
        )
    with f_col:
        sector_filter = st.selectbox(
            "Sector",
            ["All Sectors", "Information Technology", "Energy · Retail · Telecom", "Financial Services · NBFC"],
            key="explore_sector_filter",
            label_visibility="collapsed",
        )
    with b_col:
        go_clicked = st.button("Select →", key="step_company_submit", type="primary", width="stretch")

    selected_symbol: str | None = None
    if go_clicked:
        try:
            sym, _ = resolve_company_query(query)
            selected_symbol = sym
        except ValueError as exc:
            st.error(str(exc))

    matches = search_suggestions(query, limit=4) if query.strip() else []
    if matches:
        st.caption("Matching results:")
        mcols = st.columns(max(len(matches), 4), gap="small")
        for col, item in zip(mcols, matches):
            with col:
                if st.button(f"{item.symbol}", key=f"step_match_{item.symbol}", type="secondary", width="stretch"):
                    selected_symbol = item.symbol

    visible_companies = [
        c for c in FEATURED_COMPANIES if sector_filter == "All Sectors" or c.sector == sector_filter
    ]
    cols = st.columns(max(len(visible_companies), 4), gap="medium")
    for idx_e, (col, company) in enumerate(zip(cols, visible_companies)):
        ready = has_trained_hybrid_models(company.symbol)
        price, pct, dt = _latest_quote_from_db(company.symbol)
        p_str = f"{company.currency}{price:,.2f}" if price is not None else "N/A"
        pct_str = f"{pct:+.2f}%" if pct is not None else "—"
        tone = "pos" if (pct or 0.0) >= 0 else "neg"
        badge = (
            '<span class="ss-badge ss-badge-green">Hybrid AI Ready</span>'
            if ready
            else '<span class="ss-badge ss-badge-amber">Model Missing</span>'
        )
        desc = _COMPANY_DESCRIPTIONS.get(company.symbol, company.sector)
        with col:
            st.markdown(
                f'<div class="ss-bento-card ss-delay-{idx_e}" style="min-height:218px; display:flex; flex-direction:column; justify-content:space-between; margin-bottom:0.55rem;">'
                f'<div>'
                f'<div class="ss-card-top">'
                f'<span class="ss-ticker-badge">{html_escape(company.symbol)}</span>'
                f'<span class="ss-kpi-val {tone}" style="font-size:0.82rem;">{pct_str}</span>'
                f'</div>'
                f'<div class="ss-company-name">{html_escape(company.name)}</div>'
                f'<div class="ss-quote-price" style="font-size:1.25rem; margin:0.2rem 0 0.35rem;">{p_str}</div>'
                f'<div class="ss-company-sector" style="margin-bottom:0.65rem;">{html_escape(desc)}</div>'
                f'</div>'
                f'<div style="display:flex; justify-content:space-between; align-items:center;">{badge}'
                f'<span class="ss-kpi-sub" style="margin:0;">{html_escape(dt)}</span></div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            if st.button(
                f"Analyze {company.symbol.removesuffix('.NS')}",
                key=f"pick_{company.symbol}",
                type="primary" if st.session_state.get("active_ticker") == company.symbol else "secondary",
                width="stretch",
            ):
                selected_symbol = company.symbol

    return selected_symbol


def render_step_overview(bundle: dict[str, Any]) -> None:
    """Step 3: Beginner-friendly Stock Overview."""
    quote = bundle["quote"]
    profile = bundle["profile"]
    features = bundle["features"]
    pos_class = "pos" if quote.day_change >= 0 else "neg"
    arrow = "▲" if quote.day_change >= 0 else "▼"

    st.markdown(
        f"""
        <div class="ss-quote-strip">
          <div>
            <div class="ss-quote-symbol">{html_escape(quote.symbol)} · {html_escape(profile.exchange)} · {html_escape(profile.sector)}</div>
            <div class="ss-quote-name">{html_escape(quote.company_name)}</div>
            <div style="color:#77736B; font-size:0.78rem; margin-top:0.2rem;">
              Latest available market data as of <strong>{quote.as_of_date}</strong> · {html_escape(bundle['data_source'])}
            </div>
          </div>
          <div style="text-align:right;">
            <div class="ss-quote-price">{html_escape(quote.currency)}{quote.latest_close:,.2f}</div>
            <div style="margin-top:0.35rem;">
              <span class="ss-delta-pill {pos_class}">{arrow} {quote.day_change:+.2f} ({quote.day_change_pct:+.2f}%)</span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    desc = _COMPANY_DESCRIPTIONS.get(profile.symbol, f"{profile.name} operates in {profile.sector}.")
    st.caption(desc)

    is_offline = "offline" in str(bundle.get("data_source", "")).lower()
    fresh_badge = (
        '<span class="ss-badge ss-badge-amber">Delayed / Offline SQLite Cache</span>'
        if is_offline
        else '<span class="ss-badge ss-badge-green">Adjusted Daily Close (Not Live Intraday)</span>'
    )
    hyb_trained = (bundle["hybrid"].metadata or {}).get("trained_at", "N/A")
    st.markdown(
        f'<div style="display:flex; flex-wrap:wrap; align-items:center; gap:0.65rem; margin-bottom:0.55rem; font-size:0.78rem; color:#77736B;">'
        f'{fresh_badge}'
        f'<span>Last market date: <strong style="color:#252525;">{quote.as_of_date}</strong></span>'
        f'<span>· Source: <strong style="color:#252525;">{html_escape(bundle["data_source"])}</strong></span>'
        f'<span>· Model trained: <strong style="color:#252525;">{html_escape(str(hyb_trained)[:10])}</strong></span>'
        f'</div>',
        unsafe_allow_html=True,
    )

    st.markdown(
        f"""
        <div class="ss-kpi-grid" style="grid-template-columns: repeat(4, minmax(0, 1fr));">
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">Latest Close</div>
            <div class="ss-kpi-val">{html_escape(quote.currency)}{quote.latest_close:,.2f}</div>
            <div class="ss-kpi-sub">Prev close {html_escape(quote.currency)}{quote.previous_close:,.2f}</div>
          </div>
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">Daily Change</div>
            <div class="ss-kpi-val {pos_class}">{quote.day_change_pct:+.2f}%</div>
            <div class="ss-kpi-sub">{html_escape(quote.currency)}{quote.day_change:+.2f} on {quote.as_of_date}</div>
          </div>
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">Trading Volume</div>
            <div class="ss-kpi-val">{_fmt_vol(quote.volume)}</div>
            <div class="ss-kpi-sub">{quote.volume:,.0f} shares traded</div>
          </div>
          <div class="ss-kpi-cell">
            <div class="ss-kpi-label">5-Year Price Range</div>
            <div class="ss-kpi-val">{html_escape(quote.currency)}{quote.period_low:,.0f} – {html_escape(quote.currency)}{quote.period_high:,.0f}</div>
            <div class="ss-kpi-sub">{quote.session_count:,} trading sessions</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    active_tf = str(st.session_state.get("overview_tf", "1Y"))
    ctrl_left, ctrl_right = st.columns([1.8, 1.35], vertical_alignment="center", gap="medium")
    with ctrl_left:
        tf_cols = st.columns(len(TIMEFRAME_OPTIONS), gap="small")
        for col, tf in zip(tf_cols, TIMEFRAME_OPTIONS):
            with col:
                if st.button(tf, key=f"ov_tf_{tf}", type="primary" if active_tf == tf else "secondary", width="stretch"):
                    st.session_state["overview_tf"] = tf
                    st.rerun()
    with ctrl_right:
        style_col, sma_col = st.columns([1.5, 1.0], vertical_alignment="center", gap="small")
        with style_col:
            chart_style = st.segmented_control(
                "Style",
                options=["Area Line", "Candlestick"],
                default="Area Line",
                key="ov_chart_style",
                label_visibility="collapsed",
            ) or "Area Line"
        with sma_col:
            show_sma = st.toggle("Trend Lines", value=True, key="ov_show_sma")

    sliced = slice_timeframe(features, active_tf)
    st.plotly_chart(
        build_price_volume_chart(sliced, quote.symbol, quote.currency, chart_mode=chart_style, show_sma=show_sma),
        width="stretch",
        theme=None,
        config={"displaylogo": False},
    )
    st.caption(
        "Chart note: Every bar/line above shows **actual historical daily closing prices** from past trading sessions—never future predictions."
    )

    if _is_beginner_mode():
        st.info(
            f"**Beginner Snapshot:** {quote.company_name} closed at **{quote.currency}{quote.latest_close:,.2f}** "
            f"(up/down **{quote.day_change_pct:+.2f}%** vs. previous close {quote.currency}{quote.previous_close:,.2f}). "
            "Use the buttons above (1W to ALL) to see whether this stock has been rising, falling, or moving sideways."
        )

    _render_metric_guide(
        [
            "Latest Close",
            "Previous Close",
            "Daily Change",
            "Trading Volume",
            "Historical Return",
            "Volatility",
            "Market Capitalization",
            "P/E Ratio",
        ],
        title="How to understand these stock metrics (Plain-English Guide + Examples)",
    )


def render_step_forecasting(bundle: dict[str, Any]) -> None:
    """AI Insights: Real Financial Health Fundamentals + RF/LSTM Hybrid Forecast."""
    quote = bundle["quote"]
    hybrid: HybridForecastOutput = bundle["hybrid"]
    currency = quote.currency

    # Financial Health Bento Card from SQLite fundamentals
    fund = get_cached_fundamentals(quote.symbol)
    if fund:
        fcur = str(fund.get("financial_currency", "INR"))
        rev_s = format_money_compact(fund.get("total_revenue"), fcur)
        np_s = format_money_compact(fund.get("net_profit"), fcur)
        fcf_s = format_money_compact(fund.get("free_cash_flow"), fcur)
        rg = f"{fund['revenue_growth']*100:+.1f}%" if isinstance(fund.get("revenue_growth"), (int, float)) else "N/A"
        ng = f"{fund['net_profit_growth']*100:+.1f}%" if isinstance(fund.get("net_profit_growth"), (int, float)) else "N/A"
        nm = f"{fund['net_profit_margin']*100:.1f}%" if isinstance(fund.get("net_profit_margin"), (int, float)) else "N/A"
        roe = f"{fund['roe']*100:.1f}%" if isinstance(fund.get("roe"), (int, float)) else "N/A"
        de = f"{fund['debt_to_equity']:.2f}x" if isinstance(fund.get("debt_to_equity"), (int, float)) else "N/A"
        trend = str(fund.get("performance_trend", "N/A"))
        t_badge = "ss-badge-green" if trend == "Improving" else "ss-badge-red" if trend == "Declining" else "ss-badge-amber"
        st.markdown(
            f'<div class="ss-section-header" style="margin-top:0.2rem;">'
            f'<div class="ss-section-title">Financial Health — {html_escape(quote.company_name)}</div>'
            f'<span class="ss-badge {t_badge}">{html_escape(trend)} · FY {html_escape(str(fund.get("annual_period_end", "N/A")))} ({html_escape(fcur)})</span>'
            f'</div>'
            f'<div class="ss-bento-grid-4">'
            f'<div class="ss-bento-card"><div class="ss-kpi-label">Revenue (YoY)</div>'
            f'<div class="ss-kpi-val" style="font-size:1.22rem;">{rev_s}</div>'
            f'<div class="ss-kpi-sub">{rg} vs prior FY</div></div>'
            f'<div class="ss-bento-card"><div class="ss-kpi-label">Net Profit (YoY)</div>'
            f'<div class="ss-kpi-val" style="font-size:1.22rem;">{np_s}</div>'
            f'<div class="ss-kpi-sub">{ng} · Margin {nm}</div></div>'
            f'<div class="ss-bento-card"><div class="ss-kpi-label">ROE &amp; Debt/Equity</div>'
            f'<div class="ss-kpi-val" style="font-size:1.22rem;">{roe}</div>'
            f'<div class="ss-kpi-sub">D/E Ratio: {de}</div></div>'
            f'<div class="ss-bento-card"><div class="ss-kpi-label">Free Cash Flow</div>'
            f'<div class="ss-kpi-val" style="font-size:1.22rem;">{fcf_s}</div>'
            f'<div class="ss-kpi-sub">Source: Yahoo Finance</div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown(
        """
        <div class="ss-section-header" style="margin-top:0.65rem;">
          <div class="ss-section-title">AI Price Forecast · Random Forest + LSTM</div>
          <span class="ss-badge ss-badge-green">Hybrid Ensemble</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    horizon = st.select_slider(
        "Forecast Horizon (business days ahead)",
        options=[5, 10, 15, 20, 30],
        value=int(st.session_state.get("hybrid_horizon", 10)),
        key="hybrid_horizon_slider",
        help="Choose how many future business days the Random Forest and LSTM models should project.",
    )
    if horizon != int(st.session_state.get("hybrid_horizon", 10)):
        st.session_state["hybrid_horizon"] = int(horizon)
        st.rerun()

    if not hybrid.available:
        st.warning(hybrid.reason)
        return

    rf_pct = (hybrid.rf_horizon_final / quote.latest_close - 1.0) * 100.0
    lstm_pct = (hybrid.lstm_horizon_final / quote.latest_close - 1.0) * 100.0
    hyb_pct = (hybrid.hybrid_horizon_final / quote.latest_close - 1.0) * 100.0

    def _tone(v: float) -> str:
        return "pos" if v >= 0 else "neg"

    st.markdown(
        f"""
        <div class="ss-bento-grid-3">
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Random Forest Forecast ({hybrid.horizon_days}D)</div>
            <div class="ss-quote-price" style="font-size:1.5rem;">{currency}{hybrid.rf_horizon_final:,.2f}</div>
            <div class="ss-kpi-val {_tone(rf_pct)}" style="font-size:0.9rem; margin-top:0.35rem;">{rf_pct:+.2f}% · Weight {hybrid.rf_weight * 100:.1f}%</div>
            <div class="ss-kpi-sub">Next day: {currency}{hybrid.rf_next_day:,.2f}</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">LSTM Neural Network ({hybrid.horizon_days}D)</div>
            <div class="ss-quote-price" style="font-size:1.5rem;">{currency}{hybrid.lstm_horizon_final:,.2f}</div>
            <div class="ss-kpi-val {_tone(lstm_pct)}" style="font-size:0.9rem; margin-top:0.35rem;">{lstm_pct:+.2f}% · Weight {hybrid.lstm_weight * 100:.1f}%</div>
            <div class="ss-kpi-sub">Next day: {currency}{hybrid.lstm_next_day:,.2f}</div>
          </div>
          <div class="ss-bento-card highlight">
            <div class="ss-kpi-label">Final Hybrid Ensemble ({hybrid.horizon_days}D)</div>
            <div class="ss-quote-price" style="font-size:1.55rem; color:#9E7D34;">{currency}{hybrid.hybrid_horizon_final:,.2f}</div>
            <div class="ss-kpi-val {_tone(hyb_pct)}" style="font-size:0.9rem; margin-top:0.35rem;">{hyb_pct:+.2f}% vs latest close ({currency}{quote.latest_close:,.2f})</div>
            <div class="ss-kpi-sub">Next day: {currency}{hybrid.hybrid_next_day:,.2f}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.plotly_chart(
        build_hybrid_forecast_chart(
            bundle["stock_data"],
            hybrid.future_dates,
            hybrid.rf_series,
            hybrid.lstm_series,
            hybrid.hybrid_series,
            currency,
        ),
        width="stretch",
        theme=None,
        config={"displaylogo": False},
    )

    left_w, right_m = st.columns([1.0, 1.45], gap="medium")
    with left_w:
        st.plotly_chart(
            build_ensemble_weights_chart(hybrid.rf_weight, hybrid.lstm_weight),
            width="stretch",
            theme=None,
            config={"displaylogo": False},
        )
        st.caption(
            "Weights are calculated automatically from each model's error (RMSE) on the separate "
            "chronological validation split—giving more voice to the model with lower error."
        )
    with right_m:
        metrics_df = pd.DataFrame(
            [
                {
                    "Model": "Random Forest Regressor",
                    "MAE": f"{currency}{hybrid.rf_metrics.get('mae', 0.0):,.2f}",
                    "RMSE": f"{currency}{hybrid.rf_metrics.get('rmse', 0.0):,.2f}",
                    "R²": f"{hybrid.rf_metrics.get('r2', 0.0):.3f}",
                    "Weight": f"{hybrid.rf_weight * 100:.1f}%",
                },
                {
                    "Model": "LSTM Neural Network",
                    "MAE": f"{currency}{hybrid.lstm_metrics.get('mae', 0.0):,.2f}",
                    "RMSE": f"{currency}{hybrid.lstm_metrics.get('rmse', 0.0):,.2f}",
                    "R²": f"{hybrid.lstm_metrics.get('r2', 0.0):.3f}",
                    "Weight": f"{hybrid.lstm_weight * 100:.1f}%",
                },
                {
                    "Model": "Final Hybrid Ensemble",
                    "MAE": f"{currency}{hybrid.hybrid_metrics.get('mae', 0.0):,.2f}",
                    "RMSE": f"{currency}{hybrid.hybrid_metrics.get('rmse', 0.0):,.2f}",
                    "R²": f"{hybrid.hybrid_metrics.get('r2', 0.0):.3f}",
                    "Weight": "100.0%",
                },
            ]
        )
        st.markdown("**Untouched Test-Set Evaluation**")
        st.dataframe(metrics_df, hide_index=True, width="stretch")
        if hybrid.hybrid_beats_both:
            st.caption("On the untouched test split, the Hybrid Ensemble achieved a lower RMSE than both individual models.")
        else:
            st.caption("On the untouched test split, the Hybrid Ensemble blended both models honestly without outperforming every individual model.")

    # Explainable AI (XAI) Forecast Breakdown
    st.markdown(
        """
        <div class="ss-section-header" style="margin-top:0.65rem;">
          <div class="ss-section-title">Explainable AI (XAI) — How This Forecast Works</div>
          <span class="ss-badge ss-badge-green">Transparent Model Reasoning</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    xai_c1, xai_c2, xai_c3 = st.columns(3, gap="small")
    with xai_c1:
        st.markdown(
            f'<div class="ss-bento-card">'
            f'<div class="ss-kpi-label">Random Forest ({currency}{hybrid.rf_horizon_final:,.2f})</div>'
            f'<div class="ss-company-sector">Uses 14 historical price &amp; momentum indicators (moving-average gaps, RSI, MACD, volatility, recent returns) to estimate price direction via decision trees.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with xai_c2:
        st.markdown(
            f'<div class="ss-bento-card">'
            f'<div class="ss-kpi-label">LSTM Neural Network ({currency}{hybrid.lstm_horizon_final:,.2f})</div>'
            f'<div class="ss-company-sector">Reads the past {hybrid.metadata.get("lookback", 60)} trading sessions in chronological order to capture sequential multi-day trend patterns.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with xai_c3:
        st.markdown(
            f'<div class="ss-bento-card highlight">'
            f'<div class="ss-kpi-label">Why Combine Them? ({currency}{hybrid.hybrid_horizon_final:,.2f})</div>'
            f'<div class="ss-company-sector">Blending RF ({hybrid.rf_weight*100:.0f}%) and LSTM ({hybrid.lstm_weight*100:.0f}%) with validation-error weights balances rule-based indicators with sequence memory.</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    real_imps = get_real_rf_feature_importances(quote.symbol, top_n=5)
    if real_imps:
        with st.expander("Real Random Forest Top Historical Signals (Calculated from Trained Model)", expanded=_is_beginner_mode()):
            st.caption(
                f"These percentages come directly from {quote.symbol}'s trained Random Forest model (`feature_importances_`), "
                "showing which historical indicators mattered most during training:"
            )
            imp_df = pd.DataFrame(
                [
                    {
                        "Signal": item["label"],
                        "Model Weight": f"{item['importance_pct']:.1f}%",
                        "Plain-English Meaning": item["description"],
                    }
                    for item in real_imps
                ]
            )
            st.dataframe(imp_df, hide_index=True, width="stretch")

    _render_metric_guide(
        ["Revenue", "Net Profit", "Profit Margin", "Forecasted Price", "MAE", "RMSE", "R² Score"],
        title="How to understand company financials & forecast metrics",
    )

    with st.expander("Technical Details — Splits, Backtest Chart & Feature Schema"):
        if hybrid.test_dates:
            st.plotly_chart(
                build_hybrid_holdout_chart(
                    hybrid.test_dates,
                    hybrid.test_actual,
                    hybrid.test_rf,
                    hybrid.test_lstm,
                    hybrid.test_hybrid,
                    currency,
                ),
                width="stretch",
                theme=None,
                config={"displaylogo": False},
            )
        meta = hybrid.metadata
        splits = meta.get("split_sizes", {})
        st.markdown(
            f"- **Training Period:** `{meta.get('data_start')}` to `{meta.get('data_end')}` ({meta.get('total_aligned_samples', 0):,} aligned samples)\n"
            f"- **Chronological Splits (no leakage):** Train `{splits.get('train', 0)}` / Validation `{splits.get('validation', 0)}` / Untouched Test `{splits.get('test', 0)}`\n"
            f"- **RF Features:** `{', '.join(meta.get('rf_features', []))}`\n"
            f"- **LSTM Lookback:** `{meta.get('lookback', 60)}` sessions\n"
            "- **Note:** Forecasts are recursive model estimates, not guaranteed future prices."
        )


def render_step_risk(bundle: dict[str, Any]) -> None:
    """Step 5: Plain-English Risk Analysis."""
    risk = bundle["risk"]
    quote = bundle["quote"]
    features = bundle["features"]

    st.markdown(
        """
        <div class="ss-section-header" style="margin-top:0.2rem;">
          <div class="ss-section-title">Risk Insights</div>
          <span class="ss-badge ss-badge-muted">Volatility &amp; Drawdown</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not risk:
        st.warning("Not enough price history to calculate volatility and drawdown metrics.")
        return

    level = str(risk["risk_level"])
    card_cls = "risk-low" if level == "Lower" else "risk-high" if level == "Higher" else "risk-mod"
    badge_cls = "ss-badge-green" if level == "Lower" else "ss-badge-red" if level == "Higher" else "ss-badge-amber"
    recent_vol = float(risk["recent_annualized_volatility"])
    full_vol = float(risk["annualized_volatility"])
    max_dd = float(risk["maximum_drawdown"])

    why_text = (
        f"Recent 20-day annualized volatility is {recent_vol:.2%} — below 20%, meaning {quote.symbol} has shown steadier daily moves."
        if level == "Lower"
        else f"Recent 20-day annualized volatility is {recent_vol:.2%} — between 20% and 40%, meaning moderate ups and downs."
        if level == "Moderate"
        else f"Recent 20-day annualized volatility is {recent_vol:.2%} — at or above 40%, meaning larger and faster price swings."
    )

    st.markdown(
        f"""
        <div class="ss-bento-card {card_cls}" style="margin-bottom:0.9rem;">
          <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.8rem;">
            <div>
              <div class="ss-kpi-label">Overall Volatility Risk Level</div>
              <div style="font-size:1.45rem; font-weight:750; color:#252525; margin-top:0.2rem;">{html_escape(level)} Risk</div>
              <div style="color:#4E4B45; font-size:0.88rem; margin-top:0.35rem;">{html_escape(why_text)}</div>
            </div>
            <span class="ss-badge {badge_cls}" style="font-size:0.85rem; padding:0.35rem 0.8rem;">Realized Volatility Band</span>
          </div>
        </div>
        <div class="ss-bento-grid-3">
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Recent 20-Day Volatility</div>
            <div class="ss-quote-price" style="font-size:1.45rem;">{recent_vol:.1%}</div>
            <div class="ss-kpi-sub">Annualized recent price swings</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">5-Year Average Volatility</div>
            <div class="ss-quote-price" style="font-size:1.45rem;">{full_vol:.1%}</div>
            <div class="ss-kpi-sub">Longer-term baseline</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Maximum Historical Drop</div>
            <div class="ss-quote-price" style="font-size:1.45rem; color:#FF4D6D;">{max_dd:.1%}</div>
            <div class="ss-kpi-sub">Worst peak-to-trough fall observed</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        st.plotly_chart(build_drawdown_chart(bundle["stock_data"]["Close"]), width="stretch", theme=None, config={"displaylogo": False})
    with c2:
        st.plotly_chart(build_return_histogram(features), width="stretch", theme=None, config={"displaylogo": False})

    with st.expander("Technical Momentum Indicators (RSI & MACD)"):
        rc, mc = st.columns(2, gap="medium")
        with rc:
            st.plotly_chart(build_rsi_chart(features.tail(180)), width="stretch", theme=None, config={"displaylogo": False})
        with mc:
            st.plotly_chart(build_macd_chart(features.tail(180)), width="stretch", theme=None, config={"displaylogo": False})


def render_step_recommendation(bundle: dict[str, Any]) -> None:
    """Step 6: AI Decision-Support Recommendation."""
    quote = bundle["quote"]
    rec = bundle["recommendation"]
    currency = quote.currency

    st.markdown(
        """
        <div class="ss-section-header" style="margin-top:0.2rem;">
          <div class="ss-section-title">Investment Recommendations</div>
          <span class="ss-badge ss-badge-amber">Decision Support Only</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not rec["available"]:
        st.warning(rec["explanation"])
        return

    label = str(rec["recommendation"])
    tone = "buy" if label == "BUY" else "sell" if label == "SELL" else "hold"
    exp_pct = float(rec["expected_change_pct"])

    st.markdown(
        f"""
        <div class="ss-rec-banner {tone}">
          <div>
            <div class="ss-kpi-label">{html_escape(quote.company_name)} ({html_escape(quote.symbol)})</div>
            <div class="ss-rec-label {tone}">{html_escape(label)}</div>
            <div style="color:#4E4B45; font-size:0.9rem; margin-top:0.35rem; max-width:650px;">
              Based on the collaborative Random Forest + LSTM forecast, recent momentum indicators, and realized volatility risk.
            </div>
          </div>
          <div style="text-align:right;">
            <div class="ss-kpi-label">Expected Change ({bundle['hybrid'].horizon_days}D)</div>
            <div class="ss-quote-price" style="font-size:1.5rem;">{exp_pct:+.2f}%</div>
            <div class="ss-kpi-sub">Risk: {html_escape(str(rec['risk_level']))}</div>
          </div>
        </div>
        <div class="ss-bento-grid-4">
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Reference Price</div>
            <div class="ss-kpi-val" style="font-size:1.25rem;">{currency}{rec['reference_price']:,.2f}</div>
            <div class="ss-kpi-sub">Actual close ({quote.as_of_date})</div>
          </div>
          <div class="ss-bento-card highlight">
            <div class="ss-kpi-label">Predicted Price</div>
            <div class="ss-kpi-val pos" style="font-size:1.25rem;">{currency}{rec['predicted_price']:,.2f}</div>
            <div class="ss-kpi-sub">Hybrid ensemble target</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Expected Move</div>
            <div class="ss-kpi-val {'pos' if exp_pct >= 0 else 'neg'}" style="font-size:1.25rem;">{exp_pct:+.2f}%</div>
            <div class="ss-kpi-sub">{bundle['hybrid'].horizon_days}-day estimate</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Risk Level</div>
            <div class="ss-kpi-val" style="font-size:1.25rem;">{html_escape(str(rec['risk_level']))}</div>
            <div class="ss-kpi-sub">Realized volatility band</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    bullets = "".join(f"<li>{html_escape(r)}</li>" for r in rec["reasons"])
    st.markdown(
        f"""
        <div class="ss-bento-card">
          <div class="ss-kpi-label">Signal Summary ({html_escape(label)})</div>
          <ul style="margin:0.45rem 0 0.25rem 1.2rem; color:#4E4B45; line-height:1.65;">{bullets}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    xai_rec = explain_recommendation_evidence(bundle, get_cached_fundamentals(quote.symbol))
    why_col, consider_col = st.columns(2, gap="medium")
    with why_col:
        with st.container(border=True):
            st.markdown("#### Why are we suggesting this?")
            for pt in xai_rec["why_points"]:
                st.markdown(f"- {pt}")
    with consider_col:
        with st.container(border=True):
            st.markdown("#### What should you consider before deciding?")
            for pt in xai_rec["consider_points"]:
                st.markdown(f"- {pt}")

    st.caption(
        "Important limitation: This signal is AI-generated educational decision support based solely on "
        "historical prices and technical patterns. It does not account for breaking news, earnings surprises, "
        "or macroeconomic shocks, and never guarantees returns or replaces personalized financial advice."
    )

    # Downloadable PDF Stock Analysis Report (real data)
    from services.database import save_report_history
    from services.pdf_reports import generate_stock_analysis_pdf

    pdf_bytes = generate_stock_analysis_pdf(bundle)
    if st.download_button(
        label=f"Download {quote.symbol} PDF Analysis Report",
        data=pdf_bytes,
        file_name=f"StockScope_{quote.symbol}_{quote.as_of_date}.pdf",
        mime="application/pdf",
        key=f"dl_pdf_{quote.symbol}",
        type="primary",
    ):
        cur_user = st.session_state.get("current_user")
        if cur_user:
            try:
                save_report_history(
                    int(cur_user["id"]),
                    quote.symbol,
                    str(quote.as_of_date),
                    float(rec["predicted_price"]) if rec.get("predicted_price") is not None else None,
                    str(rec.get("recommendation", "N/A")),
                )
            except Exception:
                pass


def render_step_summary(bundle: dict[str, Any]) -> None:
    """Step 8: Clean final executive summary + saved analysis history from SQLite."""
    quote = bundle["quote"]
    hybrid: HybridForecastOutput = bundle["hybrid"]
    risk = bundle["risk"]
    rec = bundle["recommendation"]
    currency = quote.currency

    # Persist this analysis snapshot to SQLite once per unique run.
    if hybrid.available and rec["available"]:
        try:
            save_forecast_and_recommendation(
                symbol=quote.symbol,
                as_of_date=str(quote.as_of_date),
                horizon_days=hybrid.horizon_days,
                latest_close=quote.latest_close,
                rf_pred=hybrid.rf_horizon_final,
                lstm_pred=hybrid.lstm_horizon_final,
                hybrid_pred=hybrid.hybrid_horizon_final,
                rf_weight=hybrid.rf_weight,
                lstm_weight=hybrid.lstm_weight,
                rf_metrics=hybrid.rf_metrics,
                lstm_metrics=hybrid.lstm_metrics,
                hybrid_metrics=hybrid.hybrid_metrics,
                forecast_series={
                    "dates": hybrid.future_dates,
                    "rf": hybrid.rf_series,
                    "lstm": hybrid.lstm_series,
                    "hybrid": hybrid.hybrid_series,
                },
                recommendation=str(rec["recommendation"]),
                expected_change_pct=float(rec["expected_change_pct"]),
                risk_level=str(rec["risk_level"]),
                annualized_volatility=float(risk["recent_annualized_volatility"]) if risk else None,
                max_drawdown=float(risk["maximum_drawdown"]) if risk else None,
                explanation=str(rec["explanation"]),
                reasons=list(rec["reasons"]),
            )
        except Exception:
            pass

    st.markdown(
        f"""
        <div class="ss-section-header" style="margin-top:1.1rem;">
          <div class="ss-section-title">Analysis Summary — {html_escape(quote.company_name)}</div>
          <span class="ss-badge ss-badge-green">Saved to SQLite</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    exp_str = f"{rec['expected_change_pct']:+.2f}%" if rec.get("expected_change_pct") is not None else "N/A"
    hyb_str = f"{currency}{hybrid.hybrid_horizon_final:,.2f}" if hybrid.available else "Unavailable"
    rf_str = f"{currency}{hybrid.rf_horizon_final:,.2f}" if hybrid.available else "Unavailable"
    lstm_str = f"{currency}{hybrid.lstm_horizon_final:,.2f}" if hybrid.available else "Unavailable"

    st.markdown(
        f"""
        <div class="ss-bento-grid-4">
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Stock Overview</div>
            <div class="ss-kpi-val">{currency}{quote.latest_close:,.2f}</div>
            <div class="ss-kpi-sub">{quote.day_change_pct:+.2f}% on {quote.as_of_date}</div>
          </div>
          <div class="ss-bento-card highlight">
            <div class="ss-kpi-label">Hybrid Forecast ({hybrid.horizon_days}D)</div>
            <div class="ss-kpi-val pos">{hyb_str}</div>
            <div class="ss-kpi-sub">RF {rf_str} · LSTM {lstm_str}</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">Risk Assessment</div>
            <div class="ss-kpi-val">{html_escape(str(rec['risk_level']))}</div>
            <div class="ss-kpi-sub">Volatility-based band</div>
          </div>
          <div class="ss-bento-card">
            <div class="ss-kpi-label">AI Signal</div>
            <div class="ss-kpi-val">{html_escape(str(rec['recommendation']))}</div>
            <div class="ss-kpi-sub">Expected move {exp_str}</div>
          </div>
        </div>
        <div class="ss-bento-card" style="margin-bottom:0.9rem;">
          <div class="ss-kpi-label">Key Takeaway</div>
          <p style="margin:0.4rem 0 0; color:#4E4B45; line-height:1.6;">{html_escape(str(rec['explanation']))}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("**Previous Saved Analyses (SQLite History)**")
    try:
        rows = get_recent_analyses(limit=10)
    except Exception:
        rows = []
    if rows:
        hist_df = pd.DataFrame(
            [
                {
                    "Symbol": r["symbol"],
                    "Data Date": r["as_of_date"],
                    "Horizon": f"{r['horizon_days']}D",
                    "Close": f"₹{r['latest_close']:,.2f}",
                    "RF": f"₹{r['rf_pred']:,.2f}",
                    "LSTM": f"₹{r['lstm_pred']:,.2f}",
                    "Hybrid": f"₹{r['hybrid_pred']:,.2f}",
                    "Expected %": f"{(r['expected_change_pct'] or 0.0):+.2f}%",
                    "Risk": r["risk_level"] or "N/A",
                    "Signal": r["recommendation"] or "N/A",
                }
                for r in rows
            ]
        )
        st.dataframe(hist_df, hide_index=True, width="stretch")
    else:
        st.caption("Your completed company analyses will appear here automatically.")
