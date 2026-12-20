"""Dedicated AI Insights page: Gemini AI assistant, financial explanations, comparisons, and insights."""

from __future__ import annotations

from html import escape
from typing import Any

import streamlit as st

from services.gemini_assistant import ask_stockscope_assistant, is_gemini_configured
from ui.chatbot import _build_combined_context
from ui.comparison import render_comparison_page


_GLOSSARY_ITEMS: list[tuple[str, str, str]] = [
    (
        "Total Revenue & Revenue Growth",
        "Total money a company earns from selling products or services before deducting expenses.",
        "Steady positive revenue growth shows demand for the business is expanding.",
    ),
    (
        "Net Profit & Profit Margin",
        "Actual earnings left after paying operating costs, interest, and taxes.",
        "A healthy profit margin means the company converts sales efficiently into bottom-line earnings.",
    ),
    (
        "Debt-to-Equity & ROE",
        "Debt-to-Equity compares borrowed funds to shareholder capital; ROE measures profit earned per rupee of equity.",
        "Lower leverage paired with consistent ROE generally indicates stronger balance-sheet resilience.",
    ),
    (
        "Random Forest & LSTM Hybrid",
        "Random Forest captures non-linear indicator rules; LSTM models sequential price patterns.",
        "Combining both with validation-based weights balances trend memory and feature-based signals.",
    ),
    (
        "MAE, RMSE & R²",
        "MAE is average rupee error; RMSE penalizes larger misses; R² measures variance explained on untouched test data.",
        "Lower MAE/RMSE and higher R² on out-of-sample data indicate tighter historical backtest accuracy.",
    ),
    (
        "Annualized Volatility & Drawdown",
        "Volatility measures typical daily swing intensity; max drawdown shows the worst peak-to-trough drop.",
        "Higher volatility means wider price swings and greater short-term downside risk.",
    ),
]


def _render_ai_workspace(bundle: dict[str, Any] | None) -> None:
    """Render an inline, full-featured Gemini AI chat & insights workspace."""
    gemini_ready = is_gemini_configured()
    badge_text = "Gemini Live Connected" if gemini_ready else "Grounded Local Fallback"
    badge_color = "#10B981" if gemini_ready else "#F59E0B"

    active_company = (bundle or {}).get("name") or "All Supported Companies"
    active_ticker = (bundle or {}).get("ticker") or ""

    st.markdown(
        f"""
        <div class="ss-card ss-animate">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.75rem;">
                <div>
                    <div class="ss-kpi-label">Interactive AI Financial Research Assistant</div>
                    <h3 style="margin:0.2rem 0 0 0;">StockScope Gemini Insights — {escape(active_company)}</h3>
                    <p class="ss-muted" style="margin:0.25rem 0 0 0;">
                        Ask about profitability, revenue &amp; debt health, Random Forest + LSTM forecasts,
                        company comparisons, or personalized portfolio allocation.
                    </p>
                </div>
                <span style="padding:0.35rem 0.75rem;border-radius:999px;font-size:0.78rem;font-weight:600;
                    border:1px solid {badge_color};color:{badge_color};background:rgba(16,185,129,0.08);">
                    {badge_text}
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "ai_insights_history" not in st.session_state:
        st.session_state["ai_insights_history"] = [
            {
                "role": "assistant",
                "content": (
                    "Welcome to **StockScope AI Insights**. I have access to live market snapshots, "
                    "reported company fundamentals, Random Forest + LSTM forecasts, risk indicators, "
                    "and your saved portfolio. Pick a suggested question below or ask your own."
                ),
            }
        ]

    # Suggested prompt chips
    target_name = (bundle or {}).get("short_name") or (bundle or {}).get("name") or "Reliance"
    suggestions = [
        f"Is {target_name} profitable and financially healthy?",
        f"Explain {target_name}'s Random Forest and LSTM forecast.",
        "Compare Reliance, TCS, and Infosys.",
        "I have ₹10,000. How should I compare these options?",
        "What are the main risks of investing in Bajaj Finance?",
    ]
    st.markdown("**Suggested Questions**")
    chip_cols = st.columns(len(suggestions), gap="small")
    queued_prompt: str | None = None
    for idx, (col, prompt_text) in enumerate(zip(chip_cols, suggestions)):
        with col:
            if st.button(prompt_text, key=f"ai_ins_chip_{idx}", width="stretch"):
                queued_prompt = prompt_text

    # Chat history display
    chat_container = st.container(border=True)
    with chat_container:
        for msg in st.session_state["ai_insights_history"]:
            role = "user" if msg.get("role") == "user" else "assistant"
            with st.chat_message(role):
                st.markdown(msg.get("content", ""))

    # Input bar + Clear button
    in_col, clr_col = st.columns([5, 1], gap="small")
    with in_col:
        user_q = st.chat_input(
            f"Ask StockScope AI about {active_ticker or 'Reliance, TCS, Infosys, Bajaj Finance'}...",
            key="ai_insights_chat_input",
        )
    with clr_col:
        if st.button("Clear Chat", key="ai_ins_clear", width="stretch"):
            st.session_state["ai_insights_history"] = st.session_state["ai_insights_history"][:1]
            st.rerun()

    final_prompt = queued_prompt or user_q
    if final_prompt and final_prompt.strip():
        clean_q = final_prompt.strip()
        history = list(st.session_state["ai_insights_history"])
        history.append({"role": "user", "content": clean_q})
        ctx = _build_combined_context()
        with st.spinner("Analyzing fundamentals, forecasts, and risk context..."):
            reply = ask_stockscope_assistant(clean_q, history[:-1], ctx)
        footer_note = f"\n\n*Source: {reply.mode}" + (f" ({reply.model_used})" if reply.model_used else "") + "*"
        history.append({"role": "assistant", "content": reply.text + footer_note})
        st.session_state["ai_insights_history"] = history
        st.rerun()


def _render_financial_explanations(bundle: dict[str, Any] | None) -> None:
    """Render plain-English financial explanations and selected company fundamental highlights."""
    if bundle and bundle.get("fundamentals"):
        f = bundle["fundamentals"]
        company = bundle.get("name", bundle.get("ticker", "Selected Stock"))
        st.markdown(f"### Financial Snapshot Explained — {company}")
        c1, c2, c3, c4 = st.columns(4, gap="small")
        c1.metric("Total Revenue", str(f.get("revenue_fmt") or f.get("total_revenue_fmt") or "Unavailable"))
        c2.metric("Net Profit", str(f.get("net_income_fmt") or f.get("net_profit_fmt") or "Unavailable"))
        c3.metric("Profit Margin", str(f.get("profit_margin_fmt") or "Unavailable"))
        c4.metric("Debt-to-Equity", str(f.get("debt_to_equity_fmt") or "Unavailable"))
        if f.get("health_summary"):
            st.info(f["health_summary"])
    else:
        st.info("Select a company in **Explore Stocks** or **Stock Analysis** to see its live fundamental snapshot here alongside the financial guide.")

    st.markdown("### Beginner-Friendly Financial Guide")
    cols = st.columns(2, gap="medium")
    for idx, (title, definition, why_it_matters) in enumerate(_GLOSSARY_ITEMS):
        with cols[idx % 2]:
            st.markdown(
                f"""
                <div class="ss-card ss-animate" style="margin-bottom:0.8rem;">
                    <div style="font-weight:700;color:#F8FAFC;margin-bottom:0.35rem;">{escape(title)}</div>
                    <p style="font-size:0.88rem;color:#CBD5E1;margin:0 0 0.35rem 0;">{escape(definition)}</p>
                    <p style="font-size:0.82rem;color:#10B981;margin:0;"><strong>Why it matters:</strong> {escape(why_it_matters)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )


def _attr(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _render_generated_insights(bundle: dict[str, Any] | None) -> None:
    """Render grounded AI-generated insights for the active company & ensemble."""
    if not bundle:
        st.info("Choose a company from **Explore Stocks** to view its AI forecast interpretation, risk drivers, and key takeaways.")
        return

    company = bundle.get("profile") or bundle.get("company")
    quote = bundle.get("quote")
    name = (
        bundle.get("name")
        or _attr(quote, "company_name")
        or _attr(company, "name")
        or bundle.get("ticker")
        or "Company"
    )
    ticker = (
        bundle.get("ticker")
        or _attr(quote, "symbol")
        or _attr(company, "symbol")
        or ""
    )
    rec = bundle.get("recommendation")
    risk = bundle.get("risk")
    hybrid = bundle.get("hybrid")

    latest_close = float(bundle.get("latest_close") or _attr(hybrid, "latest_close", 0.0) or 0.0)
    hybrid_price = float(
        _attr(hybrid, "hybrid_horizon_final")
        or _attr(hybrid, "hybrid_price")
        or latest_close
    )
    exp_pct = ((hybrid_price / latest_close) - 1.0) * 100.0 if latest_close else 0.0
    risk_level = str(_attr(risk, "level") or _attr(risk, "risk_level") or "Moderate")
    rec_signal = str(_attr(rec, "signal") or _attr(rec, "action") or "HOLD")
    rec_reason = str(
        _attr(rec, "explanation")
        or _attr(rec, "rationale")
        or "Grounded in model forecast and historical volatility."
    )
    risk_reason = str(
        _attr(risk, "explanation")
        or _attr(risk, "summary")
        or "Computed from annualized volatility and recent price drawdowns."
    )

    st.markdown(f"### AI-Generated Insights — {name} ({ticker})")
    col_a, col_b, col_c = st.columns(3, gap="small")
    col_a.metric("Latest Price", f"₹{latest_close:,.2f}")
    col_b.metric("Hybrid Forecast", f"₹{hybrid_price:,.2f}", f"{exp_pct:+.2f}%")
    col_c.metric("Risk Level", risk_level)

    with st.container(border=True):
        st.markdown(f"**Signal:** `{rec_signal}` — {rec_reason}")
        st.markdown(f"**Risk Drivers:** {risk_reason}")
        st.caption("All AI insights are decision support grounded in historical market data and model outputs—never guaranteed investment advice.")

    if st.button("Generate Deep AI Summary with Gemini", key="ai_ins_deep_summary", type="primary"):
        ctx = _build_combined_context()
        prompt = (
            f"Give a structured beginner-friendly summary for {name} ({ticker}) covering: "
            "1) current performance & fundamentals, 2) Random Forest vs LSTM vs Hybrid forecast, "
            "3) key risk factors, and 4) what the current recommendation means."
        )
        with st.spinner("Generating Gemini analysis..."):
            reply = ask_stockscope_assistant(prompt, [], ctx)
        st.session_state["ai_insights_last_summary"] = reply.text
        st.session_state["ai_insights_last_mode"] = reply.mode

    if st.session_state.get("ai_insights_last_summary"):
        with st.container(border=True):
            st.markdown(st.session_state["ai_insights_last_summary"])
            st.caption(f"Generated via {st.session_state.get('ai_insights_last_mode', 'gemini')}")


def render_ai_insights_page(bundle: dict[str, Any] | None = None) -> None:
    """Render the unified AI Insights hub with Gemini chat, financial explanations, comparisons, and insights."""
    st.markdown(
        """
        <div style="margin-bottom:0.6rem;">
            <span class="ss-kpi-label">AI Insights</span>
            <h2 style="margin:0.15rem 0 0.25rem 0;">Gemini AI Research, Financial Explanations &amp; Comparisons</h2>
            <p class="ss-muted" style="margin:0;">
                Ask the Gemini assistant anything about supported stocks, read plain-English financial guides,
                compare companies side by side, or generate a grounded AI summary.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab_chat, tab_explain, tab_compare, tab_summary = st.tabs(
        ["Gemini AI Assistant", "Financial Explanations", "Company Comparisons", "AI-Generated Insights"]
    )
    with tab_chat:
        _render_ai_workspace(bundle)
    with tab_explain:
        _render_financial_explanations(bundle)
    with tab_compare:
        render_comparison_page()
    with tab_summary:
        _render_generated_insights(bundle)
