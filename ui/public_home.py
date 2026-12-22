
"""Public Landing Page for unauthenticated visitors to StockScope."""

from __future__ import annotations

from datetime import date, timedelta
from html import escape as html_escape

import pandas as pd
import streamlit as st

from services.analysis_pipeline import load_cached_market_data
from services.companies import FEATURED_COMPANIES
from services.database import load_historical_prices, save_historical_prices
from services.fundamentals import get_all_cached_fundamentals
from services.gemini_assistant import ask_stockscope_assistant, is_gemini_configured
from ui.hero_showcase import render_public_hero_showcase

PUBLIC_CHAT_LIMIT = 5
PUBLIC_CHAT_MAX_CHARS = 400

_PUBLIC_WELCOME = (
    "Hi! I'm **StockScope AI**. Try asking me about **Reliance, TCS, Infosys, or Bajaj Finance**, "
    "what **revenue vs. net profit** means, or how **Random Forest and LSTM** work together!"
)

_RESTRICTED_KEYWORDS = (
    "my portfolio",
    "my holding",
    "my watchlist",
    "my budget",
    "my account",
    "saved chat",
    "admin",
    "where should i invest",
    "should i buy",
    "should i sell",
)

_COMPANY_BLURBS: dict[str, str] = {
    "RELIANCE.NS": "Diversified leader across Jio telecom, retail, and energy.",
    "TCS.NS": "Global IT services, cloud, and enterprise consulting leader.",
    "INFY.NS": "Digital transformation and software engineering multinational.",
    "BAJFINANCE.NS": "India's prominent consumer lending and NBFC franchise.",
}

@st.cache_data(ttl=900, show_spinner=False)
def _latest_quote(symbol: str) -> tuple[float | None, float | None, str]:
    """Get the latest valid closing price from SQLite or Yahoo Finance."""

    try:
        # First, try loading saved historical prices.
        try:
            df = load_historical_prices(symbol)
        except Exception as exc:
            print(f"SQLite read error for {symbol}: {exc}")
            df = pd.DataFrame()

        # If no saved data exists, download five years of history.
        if df.empty:
            end_date = date.today()
            start_date = end_date - timedelta(days=5 * 365)

            df = load_cached_market_data(
                symbol,
                start_date,
                end_date,
            )

            # Save downloaded history for future visits.
            if not df.empty:
                try:
                    save_historical_prices(symbol, df)
                except Exception as exc:
                    print(f"SQLite save error for {symbol}: {exc}")

        # Check that valid closing prices exist.
        if df is None or df.empty or "Close" not in df.columns:
            return None, None, "N/A"

        df = df.copy()
        df["Close"] = pd.to_numeric(df["Close"], errors="coerce")
        df = df.dropna(subset=["Close"])
        df = df[df["Close"] > 0]
        df = df.sort_index()

        if df.empty:
            return None, None, "N/A"

        last_close = float(df["Close"].iloc[-1])

        prev_close = (
            float(df["Close"].iloc[-2])
            if len(df) > 1
            else last_close
        )

        pct = (
            ((last_close / prev_close) - 1.0) * 100.0
            if prev_close
            else 0.0
        )

        dt = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d")

        return last_close, pct, dt

    except Exception as exc:
        print(f"Homepage quote error for {symbol}: {exc}")
        return None, None, "N/A"

def _build_public_context() -> dict:
    """Build strictly public-safe context without user-specific information."""

    quotes = {}

    for c in FEATURED_COMPANIES:
        price, pct, dt = _latest_quote(c.symbol)

        if price is not None:
            quotes[c.symbol] = {
                "name": c.name,
                "latest_close": round(price, 2),
                "day_change_pct": round(pct or 0.0, 2),
                "as_of_date": dt,
                "currency": c.currency,
            }

    try:
        funds = get_all_cached_fundamentals()
    except Exception:
        funds = {}

    return {
        "access_mode": "public_demo",
        "active_page": "Public Homepage",
        "supported_companies": quotes,
        "all_fundamentals": funds,
    }

def _render_public_ai_demo() -> str | None:
    """Render the public Gemini AI Assistant demo section."""

    st.markdown(
        '<div class="ss-section-header" style="margin-top:1.25rem;">'
        '<div class="ss-section-title">Meet Your AI Stock Market Assistant</div>'
        '<span class="ss-badge ss-badge-green">Public AI Demo</span></div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Have questions about the stock market? Ask our AI assistant about companies, "
        "financial performance, stock trends and how StockScope works."
    )

    st.session_state.setdefault("public_chat_open", True)
    st.session_state.setdefault("public_chat_count", 0)
    st.session_state.setdefault(
        "public_chat_messages",
        [{"role": "assistant", "content": _PUBLIC_WELCOME}],
    )
    st.session_state.setdefault("public_chat_restricted", False)

    action: str | None = None

    used = int(st.session_state["public_chat_count"])
    remaining = max(0, PUBLIC_CHAT_LIMIT - used)

    t1, t2, t3 = st.columns([1.3, 2.2, 0.8], vertical_alignment="center")

    with t1:
        toggle_lbl = (
            "Hide AI Assistant"
            if st.session_state["public_chat_open"]
            else "✦ Open AI Assistant"
        )

        if st.button(
            toggle_lbl,
            key="pub_chat_toggle_btn",
            type="secondary",
            width="stretch",
        ):
            st.session_state["public_chat_open"] = not st.session_state["public_chat_open"]
            st.rerun()

    with t2:
        mode_badge = (
            '<span class="ss-badge ss-badge-green">Gemini Live</span>'
            if is_gemini_configured()
            else '<span class="ss-badge ss-badge-muted">Local Mode</span>'
        )

        st.markdown(
            f'<div style="display:flex; align-items:center; gap:0.5rem;">'
            f'{mode_badge}'
            f'<span style="color:#94A3B8; font-size:0.8rem;">'
            f'{remaining} / {PUBLIC_CHAT_LIMIT} free demo questions remaining'
            f'</span></div>',
            unsafe_allow_html=True,
        )

    with t3:
        if st.button(
            "Clear Chat",
            key="pub_chat_clear_btn",
            type="secondary",
            width="stretch",
        ):
            st.session_state["public_chat_messages"] = [
                {"role": "assistant", "content": _PUBLIC_WELCOME}
            ]
            st.session_state["public_chat_restricted"] = False
            st.rerun()

    if not st.session_state["public_chat_open"]:
        return None

    def _ask_public(q_text: str) -> None:
        cleaned = q_text.strip()

        if not cleaned:
            st.warning("Please enter a question before sending.")
            return

        if len(cleaned) > PUBLIC_CHAT_MAX_CHARS:
            st.warning(
                f"Please keep demo questions under {PUBLIC_CHAT_MAX_CHARS} characters."
            )
            return

        if int(st.session_state["public_chat_count"]) >= PUBLIC_CHAT_LIMIT:
            st.session_state["public_chat_restricted"] = True
            return

        lowered = cleaned.lower()

        if any(k in lowered for k in _RESTRICTED_KEYWORDS):
            st.session_state["public_chat_restricted"] = True
            st.session_state["public_chat_messages"].append(
                {"role": "user", "content": cleaned}
            )
            st.session_state["public_chat_messages"].append(
                {
                    "role": "assistant",
                    "content": (
                        "Sign in to unlock personalized AI insights and "
                        "the complete StockScope experience."
                    ),
                }
            )
            return

        st.session_state["public_chat_restricted"] = False

        history = list(st.session_state["public_chat_messages"])
        history.append({"role": "user", "content": cleaned})

        typing_slot = st.empty()

        typing_slot.markdown(
            '<div class="ss-typing-row">'
            '<span class="ss-typing-dots"><span></span><span></span><span></span></span>'
            '<span>StockScope AI is thinking…</span></div>',
            unsafe_allow_html=True,
        )

        try:
            reply = ask_stockscope_assistant(
                cleaned,
                history[:-1],
                _build_public_context(),
            )
        except Exception as exc:
            print(f"Public chatbot error: {exc}")
            st.error("The AI assistant could not respond. Please try again.")
            return
        finally:
            typing_slot.empty()

        history.append(
            {"role": "assistant", "content": reply.text}
        )

        st.session_state["public_chat_messages"] = history
        st.session_state["public_chat_count"] = (
            int(st.session_state["public_chat_count"]) + 1
        )

    with st.container(border=True):
        with st.container(height=250, border=False):
            for msg in st.session_state["public_chat_messages"]:
                with st.chat_message(msg["role"]):
                    st.markdown(msg["content"])

        q_cols = st.columns(4, gap="small")

        samples = [
            ("Revenue vs Profit", "Explain the difference between revenue and net profit."),
            ("RF & LSTM?", "How do Random Forest and LSTM work in StockScope?"),
            ("Reliance Profit?", "Is Reliance a profitable company?"),
            ("TCS vs Infosys", "Compare TCS and Infosys."),
        ]

        for col, (lbl, prompt_txt) in zip(q_cols, samples):
            with col:
                if st.button(
                    lbl,
                    key=f"pub_chat_chip_{lbl}",
                    type="secondary",
                    width="stretch",
                ):
                    _ask_public(prompt_txt)
                    st.rerun()

        with st.form("pub_chat_form", clear_on_submit=True):
            ic, sc = st.columns([4.2, 1.0], vertical_alignment="center")

            with ic:
                pub_q = st.text_input(
                    "Ask a stock market question",
                    placeholder=(
                        "Ask about Reliance, TCS, Infosys, Bajaj Finance, "
                        "or how forecasts work…"
                    ),
                    label_visibility="collapsed",
                    key="pub_chat_input",
                )

            with sc:
                sent = st.form_submit_button(
                    "Send",
                    type="primary",
                    width="stretch",
                )

            if sent:
                _ask_public(pub_q)
                st.rerun()

        if (
            st.session_state.get("public_chat_restricted")
            or int(st.session_state["public_chat_count"]) >= PUBLIC_CHAT_LIMIT
        ):
            st.info(
                "Sign in to unlock personalized AI insights and the complete "
                "StockScope experience."
            )

            r1, r2, _ = st.columns([1.0, 1.2, 2.0], gap="small")

            with r1:
                if st.button(
                    "Sign In",
                    key="pub_chat_signin_cta",
                    type="secondary",
                    width="stretch",
                ):
                    action = "auth_signin"

            with r2:
                if st.button(
                    "Create Account",
                    key="pub_chat_signup_cta",
                    type="primary",
                    width="stretch",
                ):
                    action = "auth_signup"

    return action

def render_public_landing_page() -> str | None:
    """Render the public homepage."""

    try:
        hero_df = load_historical_prices("RELIANCE.NS")

        if hero_df.empty:
            hero_df = load_cached_market_data(
                "RELIANCE.NS",
                date.today() - timedelta(days=5 * 365),
                date.today(),
            )

            if not hero_df.empty:
                try:
                    save_historical_prices("RELIANCE.NS", hero_df)
                except Exception as exc:
                    print(f"Hero data save error: {exc}")

    except Exception as exc:
        print(f"Hero historical data error: {exc}")
        hero_df = None

    render_public_hero_showcase(
        greeting="Smarter Stock Decisions with AI",
        symbol="RELIANCE.NS",
        ohlcv_df=hero_df,
        height=318,
    )

    c1, c2 = st.columns(2, gap="small")
    action: str | None = None

    with c1:
        if st.button(
            "Explore Further →",
            key="pub_explore_further",
            type="primary",
            width="stretch",
        ):
            action = "select"

    with c2:
        if st.button(
            "✦ AI Assistant",
            key="pub_ai_assistant_btn",
            type="secondary",
            width="stretch",
        ):
            st.session_state["chat_open"] = True
            st.rerun()

    # How It Works
    st.markdown(
        '<div class="ss-section-header" style="margin-top:1.15rem;">'
        '<div class="ss-section-title">How StockScope Works</div>'
        '<span class="ss-badge ss-badge-green">Transparent AI Pipeline</span></div>'
        '<div class="ss-bento-grid-3">'
        '<div class="ss-bento-card ss-delay-0">'
        '<div class="ss-step-num">◎</div>'
        '<div class="ss-company-name">Real Market Data &amp; Fundamentals</div>'
        '<div class="ss-company-sector">Five years of adjusted NSE prices plus annual revenue, net profit, margins, debt, ROE, and cash flow cached in SQLite.</div>'
        '</div>'
        '<div class="ss-bento-card highlight ss-delay-1">'
        '<div class="ss-step-num">◈</div>'
        '<div class="ss-company-name">Hybrid RF + LSTM Forecasts</div>'
        '<div class="ss-company-sector">Two complementary models trained chronologically and blended with validation-based inverse-RMSE weights — zero guesswork.</div>'
        '</div>'
        '<div class="ss-bento-card ss-delay-2">'
        '<div class="ss-step-num">✦</div>'
        '<div class="ss-company-name">Risk, Signals &amp; Gemini AI</div>'
        '<div class="ss-company-sector">Understand volatility, BUY / HOLD / SELL decision support, portfolio P&amp;L, and ask Gemini AI questions in plain language.</div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # Supported Companies
    st.markdown(
        '<div class="ss-section-header">'
        '<div class="ss-section-title">Supported Companies</div>'
        '<span class="ss-badge ss-badge-muted">Sign In Required to Explore</span></div>',
        unsafe_allow_html=True,
    )

    cols = st.columns(4, gap="small")

    for i, (col, c) in enumerate(zip(cols, FEATURED_COMPANIES)):
        price, pct, dt = _latest_quote(c.symbol)

        p_str = f"{c.currency}{price:,.2f}" if price is not None else "N/A"
        pct_str = f"{pct:+.2f}%" if pct is not None else "—"
        tone = "pos" if (pct or 0.0) >= 0 else "neg"

        with col:
            st.markdown(
                f'<div class="ss-bento-card ss-delay-{i}" '
                f'style="min-height:178px; margin-bottom:0.45rem;">'
                f'<div class="ss-card-top">'
                f'<span class="ss-ticker-badge">{html_escape(c.symbol)}</span>'
                f'<span class="ss-kpi-val {tone}" style="font-size:0.82rem;">{pct_str}</span>'
                f'</div>'
                f'<div class="ss-company-name" style="font-size:0.95rem;">'
                f'{html_escape(c.name)}</div>'
                f'<div class="ss-quote-price" '
                f'style="font-size:1.22rem; margin:0.2rem 0 0.3rem;">'
                f'{p_str}</div>'
                f'<div class="ss-company-sector">'
                f'{html_escape(_COMPANY_BLURBS.get(c.symbol, c.sector))}</div>'
                f'<div class="ss-kpi-sub" style="margin-top:0.35rem;">'
                f'As of {html_escape(dt)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if st.button(
                f"Analyze {c.symbol.removesuffix('.NS')} →",
                key=f"pub_co_{c.symbol}",
                type="secondary",
                width="stretch",
            ):
                st.session_state["active_ticker"] = c.symbol
                action = "overview"

    # Dashboard Preview & Feature Gates
    st.markdown(
        '<div class="ss-section-header">'
        '<div class="ss-section-title">Inside the StockScope Platform</div>'
        '<span class="ss-badge ss-badge-green">Full Suite After Sign-In</span></div>',
        unsafe_allow_html=True,
    )

    p1, p2, p3, p4 = st.columns(4, gap="small")

    previews = [
        ("Explore Stocks", "Search & compare NSE leaders with hybrid model readiness.", "select"),
        ("AI Insights", "RF + LSTM forecasts, weights, MAE/RMSE/R² & financial health.", "forecast"),
        ("Recommendations", "BUY / HOLD / SELL reasoning paired with volatility risk.", "recommend"),
        ("My Portfolio", "Track invested capital, live P&L & allocation donut chart.", "portfolio"),
    ]

    for i, (col, (title, desc, target)) in enumerate(
        zip((p1, p2, p3, p4), previews)
    ):
        with col:
            st.markdown(
                f'<div class="ss-bento-card ss-delay-{i}" '
                f'style="min-height:112px; margin-bottom:0.4rem;">'
                f'<div class="ss-company-name">{html_escape(title)}</div>'
                f'<div class="ss-company-sector">{html_escape(desc)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

            if st.button(
                f"Open {title}",
                key=f"pub_prev_{target}",
                type="secondary",
                width="stretch",
            ):
                action = target

    return action