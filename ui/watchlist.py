"""My Watchlist — per-user SQLite saved stocks with latest prices & quick analysis."""

from __future__ import annotations

from html import escape as html_escape
from typing import Any

import pandas as pd
import streamlit as st

from services.companies import FEATURED_COMPANIES
from services.database import (
    add_to_user_watchlist,
    get_user_watchlist,
    load_historical_prices,
    remove_from_user_watchlist,
)


def _quote_from_db(symbol: str) -> tuple[float | None, float | None, float | None, str]:
    try:
        df = load_historical_prices(symbol)
        if df.empty:
            return None, None, None, "N/A"
        last_close = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2]) if len(df) > 1 else last_close
        chg = last_close - prev_close
        pct = (chg / prev_close) * 100.0 if prev_close else 0.0
        dt = pd.Timestamp(df.index[-1]).strftime("%Y-%m-%d")
        return last_close, chg, pct, dt
    except Exception:
        return None, None, None, "N/A"


def render_watchlist_page(current_user: dict[str, Any]) -> str | None:
    """Render authenticated user's personal watchlist. Returns ticker to analyze if clicked."""
    user_id = int(current_user["id"])
    st.markdown(
        '<div class="ss-section-header" style="margin-top:0.2rem;">'
        '<div class="ss-section-title">My Watchlist</div>'
        '<span class="ss-badge ss-badge-green">Saved to Your Account</span></div>',
        unsafe_allow_html=True,
    )
    st.caption("Track your favorite stocks separately under your account. Latest prices reflect cached NSE closes.")

    watchlist = get_user_watchlist(user_id)
    saved_symbols = {w["symbol"] for w in watchlist}
    available = [c for c in FEATURED_COMPANIES if c.symbol not in saved_symbols]

    if available:
        ac1, ac2 = st.columns([3.0, 1.0], vertical_alignment="bottom")
        with ac1:
            opts = [f"{c.name} ({c.symbol})" for c in available]
            pick = st.selectbox("Add a supported stock", options=opts, key="wl_add_select")
        with ac2:
            if st.button("+ Add to Watchlist", key="wl_add_btn", type="primary", width="stretch"):
                chosen_co = available[opts.index(pick)]
                add_to_user_watchlist(user_id, chosen_co.symbol)
                st.success(f"Added {chosen_co.symbol} to your watchlist.")
                st.rerun()

    if not watchlist:
        st.info("Your watchlist is empty. Select a company above to start tracking it.")
        return None

    open_ticker: str | None = None
    cols = st.columns(min(len(watchlist), 4), gap="small")
    for idx, item in enumerate(watchlist):
        sym = str(item["symbol"])
        cur = str(item.get("currency", "₹"))
        price, chg, pct, dt = _quote_from_db(sym)
        p_str = f"{cur}{price:,.2f}" if price is not None else "N/A"
        chg_str = f"{chg:+.2f} ({pct:+.2f}%)" if (chg is not None and pct is not None) else "—"
        tone = "pos" if (chg or 0.0) >= 0 else "neg"
        with cols[idx % 4]:
            st.markdown(
                f'<div class="ss-bento-card ss-delay-{idx % 4}" style="margin-bottom:0.45rem;">'
                f'<div class="ss-card-top">'
                f'<span class="ss-ticker-badge">{html_escape(sym)}</span>'
                f'<span class="ss-kpi-val {tone}" style="font-size:0.78rem;">{chg_str}</span>'
                f'</div>'
                f'<div class="ss-company-name">{html_escape(str(item["name"]))}</div>'
                f'<div class="ss-quote-price" style="font-size:1.3rem; margin:0.25rem 0;">{p_str}</div>'
                f'<div class="ss-kpi-sub">As of {html_escape(dt)} · Added {html_escape(str(item["added_at"])[:10])}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
            bc1, bc2 = st.columns(2, gap="small")
            with bc1:
                if st.button("Analyze", key=f"wl_open_{sym}", type="primary", width="stretch"):
                    open_ticker = sym
            with bc2:
                if st.button("Remove", key=f"wl_rm_{sym}", type="secondary", width="stretch"):
                    remove_from_user_watchlist(user_id, sym)
                    st.rerun()

    return open_ticker
