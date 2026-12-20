"""Portfolio & Educational Investment Recommendations workspace."""

from __future__ import annotations

from datetime import date, timedelta
from html import escape as html_escape

import pandas as pd
import streamlit as st

from services.analysis_pipeline import load_cached_market_data
from services.companies import COMPANY_CATALOG, resolve_company_query
from services.database import (
    delete_portfolio_holding,
    load_historical_prices,
    load_portfolio_state,
    save_portfolio_settings,
    upsert_portfolio_holding,
)
from services.portfolio_engine import (
    RISK_PREFERENCES,
    PortfolioHoldingInput,
    evaluate_portfolio,
)
from ui.charts import build_portfolio_allocation_chart
from ui.theme import render_animated_kpi_card


def _init_portfolio_state() -> None:
    if not st.session_state.get("portfolio_loaded_from_db"):
        try:
            db_budget, db_risk, db_holdings = load_portfolio_state()
            st.session_state["portfolio_budget"] = db_budget
            st.session_state["portfolio_risk_pref"] = (
                db_risk if db_risk in RISK_PREFERENCES else "Moderate"
            )
            st.session_state["portfolio_holdings"] = [
                {
                    "symbol": h["symbol"],
                    "company_name": h["company_name"],
                    "shares": float(h["shares"]),
                    "purchase_price": float(h["purchase_price"]),
                }
                for h in db_holdings
            ]
        except Exception:
            st.session_state.setdefault("portfolio_budget", 250000.0)
            st.session_state.setdefault("portfolio_risk_pref", "Moderate")
            st.session_state.setdefault("portfolio_holdings", [])
        st.session_state["portfolio_loaded_from_db"] = True


def render_portfolio_page() -> None:
    """Render portfolio input controls, valuation metrics, allocation, and insights."""
    _init_portfolio_state()

    st.markdown(
        """
        <div class="ss-section-header" style="margin-top:0.2rem;">
          <div class="ss-section-title">Portfolio &amp; Educational Recommendations</div>
          <span class="ss-badge ss-badge-muted">Live Valuation · Risk Alignment</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cfg_col1, cfg_col2 = st.columns([1.2, 1.0], gap="medium")
    with cfg_col1:
        budget = st.number_input(
            "Investment Budget",
            min_value=0.0,
            value=float(st.session_state["portfolio_budget"]),
            step=10000.0,
            format="%.2f",
            key="portfolio_budget_input",
        )
        st.session_state["portfolio_budget"] = float(budget)
    with cfg_col2:
        risk_pref = st.selectbox(
            "Risk Preference",
            options=list(RISK_PREFERENCES),
            index=list(RISK_PREFERENCES).index(st.session_state["portfolio_risk_pref"]),
            key="portfolio_risk_select",
        )
        st.session_state["portfolio_risk_pref"] = risk_pref

    if (
        float(budget) != float(st.session_state.get("portfolio_last_saved_budget", -1))
        or risk_pref != st.session_state.get("portfolio_last_saved_risk")
    ):
        try:
            save_portfolio_settings(float(budget), risk_pref)
            st.session_state["portfolio_last_saved_budget"] = float(budget)
            st.session_state["portfolio_last_saved_risk"] = risk_pref
        except Exception:
            pass

    with st.container(border=True):
        st.markdown("**Add / Update Holding**")
        catalog_labels = [f"{c.name} ({c.symbol})" for c in COMPANY_CATALOG] + ["Custom symbol..."]
        c_col1, c_col2, c_col3, c_col4 = st.columns([2.0, 1.0, 1.0, 0.9], vertical_alignment="bottom")
        with c_col1:
            selected_option = st.selectbox(
                "Company Name",
                options=catalog_labels,
                key="portfolio_company_select",
            )
            custom_query = ""
            if selected_option == "Custom symbol...":
                custom_query = st.text_input(
                    "Custom Company or Ticker",
                    placeholder="e.g., HDFCBANK.NS or AAPL",
                    key="portfolio_custom_symbol",
                )
        with c_col2:
            shares_held = st.number_input(
                "Shares Held",
                min_value=0.01,
                value=10.0,
                step=1.0,
                format="%.2f",
                key="portfolio_shares_input",
            )
        with c_col3:
            purchase_price = st.number_input(
                "Purchase Price",
                min_value=0.01,
                value=1250.0,
                step=10.0,
                format="%.2f",
                key="portfolio_price_input",
            )
        with c_col4:
            add_clicked = st.button(
                "Add Holding",
                type="primary",
                key="portfolio_add_btn",
                width="stretch",
            )

        if add_clicked:
            try:
                if selected_option == "Custom symbol...":
                    symbol, profile = resolve_company_query(custom_query)
                else:
                    idx = catalog_labels.index(selected_option)
                    profile = COMPANY_CATALOG[idx]
                    symbol = profile.symbol

                holdings_list: list[dict[str, object]] = list(st.session_state["portfolio_holdings"])
                updated = False
                for entry in holdings_list:
                    if entry["symbol"] == symbol:
                        entry["shares"] = float(shares_held)
                        entry["purchase_price"] = float(purchase_price)
                        entry["company_name"] = profile.name
                        updated = True
                        break
                if not updated:
                    holdings_list.append(
                        {
                            "symbol": symbol,
                            "company_name": profile.name,
                            "shares": float(shares_held),
                            "purchase_price": float(purchase_price),
                        }
                    )
                st.session_state["portfolio_holdings"] = holdings_list
                try:
                    upsert_portfolio_holding(
                        symbol=symbol,
                        company_name=profile.name,
                        shares=float(shares_held),
                        purchase_price=float(purchase_price),
                    )
                except Exception:
                    pass
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))

    raw_holdings = st.session_state["portfolio_holdings"]
    holding_inputs = [
        PortfolioHoldingInput(
            symbol=str(h["symbol"]),
            company_name=str(h["company_name"]),
            shares=float(h["shares"]),
            purchase_price=float(h["purchase_price"]),
        )
        for h in raw_holdings
    ]

    price_history: dict[str, pd.DataFrame] = {}
    today = date.today()
    start = today - timedelta(days=365)
    for item in holding_inputs:
        try:
            price_history[item.symbol] = load_cached_market_data(item.symbol, start, today)
        except Exception:
            try:
                saved_df = load_historical_prices(item.symbol)
                if not saved_df.empty:
                    price_history[item.symbol] = saved_df
            except Exception:
                pass

    evaluation = evaluate_portfolio(
        budget=float(budget),
        risk_preference=risk_pref,
        holdings=holding_inputs,
        price_history_by_symbol=price_history,
    )

    display_currency = (
        evaluation.holdings[0].currency
        if evaluation.holdings and len({h.currency for h in evaluation.holdings}) == 1
        else "₹"
    )
    pnl_tone = "pos" if evaluation.unrealized_pnl >= 0 else "neg"
    budget_tone = "pos" if evaluation.remaining_budget >= 0 else "neg"

    k1, k2, k3, k4 = st.columns(4, gap="small")
    with k1:
        render_animated_kpi_card(
            "Portfolio Value",
            evaluation.total_value,
            prefix=display_currency,
            sub_text=f"{len(evaluation.holdings)} active position(s)",
            delay_ms=0,
        )
    with k2:
        render_animated_kpi_card(
            "Invested Amount",
            evaluation.total_invested,
            prefix=display_currency,
            sub_text=f"Budget {display_currency}{evaluation.budget:,.2f}",
            delay_ms=90,
        )
    with k3:
        render_animated_kpi_card(
            "Unrealized Profit / Loss",
            evaluation.unrealized_pnl,
            prefix=display_currency,
            signed=True,
            tone=pnl_tone,
            badge=f"{evaluation.unrealized_pnl_pct:+.2f}%",
            sub_text="Return on cost basis",
            delay_ms=180,
        )
    with k4:
        render_animated_kpi_card(
            "Unallocated Budget",
            evaluation.remaining_budget,
            prefix=display_currency,
            tone=budget_tone,
            sub_text=f"Risk profile: {evaluation.risk_preference}",
            delay_ms=270,
        )

    for warn in evaluation.warnings:
        st.warning(warn)

    if evaluation.holdings:
        table_rows = [
            {
                "Symbol": h.symbol,
                "Company": h.company_name,
                "Shares": round(h.shares, 2),
                "Buy Price": f"{h.currency}{h.purchase_price:,.2f}",
                "Current": f"{h.currency}{h.current_price:,.2f}",
                "Value": f"{h.currency}{h.current_value:,.2f}",
                "P&L": f"{h.currency}{h.unrealized_pnl:+,.2f} ({h.unrealized_pnl_pct:+.2f}%)",
                "Weight": f"{h.allocation_pct:.1f}%",
                "Risk": h.risk_level,
            }
            for h in evaluation.holdings
        ]
        st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")

        left_p, right_p = st.columns([1.05, 1.35], gap="medium")
        with left_p:
            rm_cols = st.columns([2.2, 1.0], vertical_alignment="bottom")
            with rm_cols[0]:
                to_remove = st.selectbox(
                    "Remove position",
                    options=[h.symbol for h in evaluation.holdings],
                    key="portfolio_remove_select",
                )
            with rm_cols[1]:
                if st.button("Remove", key="portfolio_remove_btn", type="secondary", width="stretch"):
                    st.session_state["portfolio_holdings"] = [
                        item for item in raw_holdings if item["symbol"] != to_remove
                    ]
                    try:
                        delete_portfolio_holding(to_remove)
                    except Exception:
                        pass
                    st.rerun()
        with right_p:
            st.plotly_chart(
                build_portfolio_allocation_chart(evaluation.holdings),
                width="stretch",
                theme=None,
                config={"displaylogo": False},
            )
    else:
        st.info("Add a holding above to view live portfolio valuation, P&L, and allocation.")

    is_beginner = str(st.session_state.get("experience_mode", "Beginner")) == "Beginner"
    with st.expander("How to understand your portfolio (Beginner Guide + Example)", expanded=is_beginner):
        st.markdown(
            "- **Total Investment:** The total money you spent buying your shares (`Shares × Buy Price`).\n"
            "- **Current Portfolio Value:** What those shares are worth at the latest available market price.\n"
            "- **Unrealized Profit / Loss:** Paper gain or loss if you sold today (`Current Value − Total Investment`).\n"
            "- **Individual Stock Allocation & Diversification:** Percentage of your money in each company. Spreading capital across different sectors lowers single-stock shock.\n"
            "- **Portfolio Risk:** Reflects how volatile your combined holdings are—concentrating >50% in one high-volatility stock increases swings.\n\n"
            "*Example:* If you invest ₹10,000 (₹5,000 in TCS + ₹5,000 in Reliance) and TCS rises +10% while Reliance falls -2%, your current value is ₹5,500 + ₹4,900 = ₹10,400 (+₹400 or +4.0% unrealized gain).\n\n"
            "*Important Note:* Holdings entered here are **simulated / manually tracked records** stored in StockScope's local SQLite database—not live brokerage executions."
        )

    st.markdown(
        """
        <div class="ss-section-header">
          <div class="ss-section-title">Educational Risk &amp; Allocation Notes</div>
          <span class="ss-badge ss-badge-amber">No Return Promises</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    rec_items = "".join(f"<li>{html_escape(note)}</li>" for note in evaluation.recommendations)
    st.markdown(
        f"""
        <div class="ss-panel">
          <ul style="margin:0.1rem 0 0 1.15rem; padding:0;">{rec_items}</ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.session_state["portfolio_context"] = {
        "holdings_count": len(evaluation.holdings),
        "risk_preference": evaluation.risk_preference,
        "total_invested_fmt": f"{display_currency}{evaluation.total_invested:,.2f}",
        "total_value_fmt": f"{display_currency}{evaluation.total_value:,.2f}",
        "unrealized_pnl_fmt": f"{display_currency}{evaluation.unrealized_pnl:+,.2f}",
        "unrealized_pnl_pct": round(evaluation.unrealized_pnl_pct, 2),
        "remaining_budget_fmt": f"{display_currency}{evaluation.remaining_budget:,.2f}",
        "recommendations": list(evaluation.recommendations),
    }

    st.markdown(
        """
        <div class="ss-section-header" style="margin-top:0.8rem;">
          <div class="ss-section-title">Portfolio AI Insights</div>
          <span class="ss-badge ss-badge-green">Gemini Decision Support</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("Generate Portfolio AI Insights", key="portfolio_ai_insights_btn", type="primary"):
        from services.gemini_assistant import ask_stockscope_assistant

        prompt = (
            "Review my current portfolio holdings, total invested value, profit/loss, "
            "remaining budget, and risk profile. Explain diversification strengths, concentration risks, "
            "and practical educational considerations without promising returns."
        )
        ctx = {
            "portfolio": st.session_state["portfolio_context"],
            "holdings": [
                {
                    "symbol": h.symbol,
                    "company": h.company_name,
                    "shares": h.shares,
                    "value": round(h.current_value, 2),
                    "pnl_pct": round(h.unrealized_pnl_pct, 2),
                    "weight_pct": round(h.allocation_pct, 1),
                    "risk": h.risk_level,
                }
                for h in evaluation.holdings
            ],
        }
        with st.spinner("Analyzing your portfolio with Gemini AI..."):
            reply = ask_stockscope_assistant(prompt, [], ctx)
        st.session_state["portfolio_ai_insight_text"] = reply.text
        st.session_state["portfolio_ai_insight_mode"] = reply.mode

    if st.session_state.get("portfolio_ai_insight_text"):
        with st.container(border=True):
            st.markdown(st.session_state["portfolio_ai_insight_text"])
            st.caption(
                f"Generated via {st.session_state.get('portfolio_ai_insight_mode', 'gemini')} · "
                "Decision support only, not guaranteed investment advice."
            )
