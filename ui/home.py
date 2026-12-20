"""Home page: prominent company search, live suggestions, and 4 featured stocks."""

from __future__ import annotations

from html import escape as html_escape

import streamlit as st

from services.companies import (
    FEATURED_COMPANIES,
    resolve_company_query,
    search_suggestions,
)


def render_home_page() -> str | None:
    """Render the StockScope Home Search page; return selected ticker if triggered."""
    st.markdown(
        """
        <div class="ss-search-hero">
          <div class="ss-eyebrow">● Dark Trading Terminal · Equity Intelligence</div>
          <h1 class="ss-hero-title">Search any listed equity. Inspect price action, AI forecasts &amp; risk in one view.</h1>
          <p class="ss-hero-sub">
            Select a featured Indian blue-chip below or search by company name or ticker symbol
            (NSE, BSE, or global equities). Validated models run automatically upon selection.
          </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    selected_ticker: str | None = None

    search_col, action_col = st.columns([4.4, 1.0], vertical_alignment="bottom")
    with search_col:
        query = st.text_input(
            "Company or symbol lookup",
            key="home_search_input",
            placeholder="Search a company or stock symbol...",
            label_visibility="collapsed",
        )
    with action_col:
        analyze_clicked = st.button(
            "Analyze →",
            key="home_search_submit",
            type="primary",
            width="stretch",
        )

    suggestions = search_suggestions(query, limit=6)
    if query.strip():
        st.caption("Matching suggestions — click any ticker to launch its terminal:")
    else:
        st.caption("Quick symbols:")

    if suggestions:
        chip_cols = st.columns(max(len(suggestions), 4), gap="small")
        for col, item in zip(chip_cols, suggestions):
            with col:
                short_name = item.name if len(item.name) <= 18 else f"{item.name[:16]}…"
                if st.button(
                    f"{item.symbol} · {short_name}",
                    key=f"suggest_{item.symbol}",
                    type="secondary",
                    width="stretch",
                ):
                    selected_ticker = item.symbol
    elif query.strip():
        st.caption(
            f"No preset match for “{query.strip()}” — press **Analyze →** to query Yahoo Finance directly."
        )

    if analyze_clicked:
        try:
            resolved_symbol, _ = resolve_company_query(query)
            selected_ticker = resolved_symbol
        except ValueError as exc:
            st.error(str(exc))

    st.markdown(
        """
        <div class="ss-section-header">
          <div class="ss-section-title">Featured Indian Equities</div>
          <span class="ss-badge ss-badge-muted">NSE Benchmark Watchlist</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    featured_cols = st.columns(4, gap="medium")
    for col, company in zip(featured_cols, FEATURED_COMPANIES):
        with col:
            model_tag = (
                '<span class="ss-badge ss-badge-green">Pretrained + Live AI</span>'
                if company.symbol == "RELIANCE.NS"
                else '<span class="ss-badge ss-badge-muted">Live Per-Ticker AI</span>'
            )
            st.markdown(
                f"""
                <div class="ss-featured-card">
                  <div class="ss-card-top">
                    <span class="ss-ticker-badge">{html_escape(company.symbol)}</span>
                    <span class="ss-exchange-tag">{html_escape(company.exchange)}</span>
                  </div>
                  <div class="ss-company-name">{html_escape(company.name)}</div>
                  <div class="ss-company-sector">{html_escape(company.sector)}</div>
                  <div style="margin-top:0.55rem;">{model_tag}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            if st.button(
                f"Open {company.symbol.removesuffix('.NS')} Terminal",
                key=f"featured_{company.symbol}",
                type="secondary",
                width="stretch",
            ):
                selected_ticker = company.symbol

    st.markdown(
        """
        <div class="ss-panel" style="margin-top:1.15rem;">
          <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:0.75rem;">
            <div>
              <div style="color:#F8FAFC; font-weight:600; font-size:0.9rem;">Model Integrity &amp; Scope Policy</div>
              <div style="color:#8B9BB4; font-size:0.82rem; margin-top:0.18rem;">
                Pretrained next-day artifacts (<code>random_forest_improved.pkl</code>, <code>lstm_model.keras</code>, <code>direction_model.pkl</code>)
                are calibrated exclusively on <strong>RELIANCE.NS</strong> and are automatically withheld on incompatible tickers.
                Per-ticker LSTM forecasting, technical indicators, and risk diagnostics adapt cleanly to each selected company.
              </div>
            </div>
            <span class="ss-badge ss-badge-amber">Educational Prototype · Not Financial Advice</span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    return selected_ticker
