"""Server-side Gemini chatbot assistant with grounded beginner-friendly fallback."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import os
from typing import Any

import requests

GEMINI_DEFAULT_MODELS: tuple[str, ...] = (
    "gemini-flash-lite-latest",
    "gemini-3.1-flash-lite-preview",
    "gemini-3-flash-preview",
)
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"


@dataclass(frozen=True)
class AssistantReply:
    """Chatbot response plus non-sensitive source metadata."""

    text: str
    mode: str  # "gemini" or "local_fallback"
    model_used: str | None = None
    note: str = ""


def resolve_gemini_api_key() -> str | None:
    """Read Gemini API key strictly on the Python server side without exposing it."""
    for env_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
        value = os.environ.get(env_name, "").strip()
        if value:
            return value

    try:
        import streamlit as st

        for secret_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            secret_val = st.secrets.get(secret_name)
            if isinstance(secret_val, str) and secret_val.strip():
                return secret_val.strip()
        gemini_section = st.secrets.get("gemini")
        if isinstance(gemini_section, Mapping):
            nested_key = gemini_section.get("api_key")
            if isinstance(nested_key, str) and nested_key.strip():
                return nested_key.strip()
    except Exception:
        pass

    return None


def is_gemini_configured() -> bool:
    """Return True when a server-side Gemini API key is available."""
    return resolve_gemini_api_key() is not None


def _system_instruction(context: dict[str, Any]) -> str:
    serialized_context = json.dumps(context, default=str, ensure_ascii=False)
    is_public = context.get("access_mode") == "public_demo"
    scope_rule = (
        "PUBLIC DEMO MODE: The visitor is NOT signed in. Answer general stock-market education, "
        "supported company fundamentals (Reliance, TCS, Infosys, Bajaj Finance), and how Random Forest, "
        "LSTM, and StockScope's hybrid approach work. Do NOT give personalized investment recommendations "
        "or reference any user portfolio. If they ask for personalized advice, portfolio analysis, or saved "
        "insights, respond with: 'Sign in to unlock personalized AI insights and the complete StockScope experience.'\n"
        if is_public
        else ""
    )
    return (
        "You are StockScope AI, a friendly, beginner-focused financial education assistant "
        "embedded inside the StockScope AI stock analysis web app. "
        + scope_rule
        + "Act as a patient stock-market educator: use simple English, explain technical concepts step by step, "
        "give practical everyday examples (e.g. for P/E ratio, revenue vs net profit, volatility, MAE/RMSE/R², and portfolio P&L), "
        "and explain stock performance, charts, technical indicators (RSI, MACD, SMA, Bollinger Bands), "
        "Random Forest Regressor vs LSTM Neural Network, hybrid ensemble weighting, "
        "risk analysis, BUY/HOLD/SELL decision-support recommendations, the current step/page, "
        "and the user's portfolio in plain language. "
        "Use ONLY the grounded application state below. Never invent prices, ratios, predictions, or confidence scores; "
        "if a metric or company detail is missing, explicitly admit that data is unavailable. "
        "Always clearly distinguish verified historical/fundamental facts from model forecasts and assumptions. "
        "Never promise or guarantee financial returns. Keep answers concise, warm, and well structured.\n\n"
        f"CURRENT STOCKSCOPE STATE:\n{serialized_context}"
    )


def _format_money(val: Any, fin_currency: str = "INR") -> str:
    if not isinstance(val, (int, float)) or val != val:
        return "N/A"
    cur = str(fin_currency).upper()
    if cur == "INR":
        return f"₹{val / 1e7:,.0f} Cr"
    if cur == "USD":
        return f"${val / 1e9:,.2f}B"
    return f"{cur} {val / 1e9:,.2f}B"


def _fmt_pct(val: Any) -> str:
    if not isinstance(val, (int, float)) or val != val:
        return "N/A"
    return f"{val * 100:+.1f}%"


def _build_fundamental_snapshot(f: dict[str, Any]) -> str:
    sym = f.get("symbol", "")
    fcur = str(f.get("financial_currency", "INR"))
    rev = _format_money(f.get("total_revenue"), fcur)
    np_val = _format_money(f.get("net_profit"), fcur)
    rg = _fmt_pct(f.get("revenue_growth"))
    ng = _fmt_pct(f.get("net_profit_growth"))
    nm = f"{f['net_profit_margin']*100:.1f}%" if isinstance(f.get("net_profit_margin"), (int, float)) else "N/A"
    om = f"{f['operating_margin']*100:.1f}%" if isinstance(f.get("operating_margin"), (int, float)) else "N/A"
    de = f"{f['debt_to_equity']:.2f}x" if isinstance(f.get("debt_to_equity"), (int, float)) else "N/A"
    roe = f"{f['roe']*100:.1f}%" if isinstance(f.get("roe"), (int, float)) else "N/A"
    fcf = _format_money(f.get("free_cash_flow"), fcur)
    trend = f.get("performance_trend", "N/A")
    period = f.get("annual_period_end", "N/A")
    return (
        f"**{sym} Financial Health** *(Annual FY ending {period}, {fcur}, Source: {f.get('source', 'Yahoo Finance')})*\n"
        f"- **Revenue:** {rev} ({rg} YoY) | **Net Profit:** {np_val} ({ng} YoY)\n"
        f"- **Margins:** Operating {om} | Net Profit Margin {nm} | **ROE:** {roe}\n"
        f"- **Debt-to-Equity:** {de} | **Free Cash Flow:** {fcf}\n"
        f"- **Trend:** **{trend}**"
    )


def _call_gemini_rest(
    api_key: str,
    question: str,
    history: list[dict[str, str]],
    context: dict[str, Any],
    timeout_seconds: int = 20,
) -> AssistantReply:
    contents: list[dict[str, Any]] = []
    for turn in history[-10:]:
        role = "model" if turn.get("role") == "assistant" else "user"
        text = str(turn.get("content", "")).strip()
        if text:
            contents.append({"role": role, "parts": [{"text": text}]})
    contents.append({"role": "user", "parts": [{"text": question.strip()}]})

    payload = {
        "system_instruction": {"parts": [{"text": _system_instruction(context)}]},
        "contents": contents,
        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 700},
    }

    last_error = "Gemini API request failed."
    for model_name in GEMINI_DEFAULT_MODELS:
        url = f"{GEMINI_API_BASE}/{model_name}:generateContent"
        try:
            response = requests.post(
                url,
                headers={
                    "Content-Type": "application/json",
                    "x-goog-api-key": api_key,
                },
                json=payload,
                timeout=timeout_seconds,
            )
            if response.status_code == 404:
                last_error = f"Model {model_name} unavailable."
                continue
            if response.status_code >= 400:
                last_error = f"Gemini HTTP {response.status_code}."
                continue

            body = response.json()
            candidates = body.get("candidates") or []
            if not candidates:
                last_error = "Gemini returned no response candidates."
                continue
            parts = candidates[0].get("content", {}).get("parts") or []
            text_chunks = [str(p.get("text", "")) for p in parts if p.get("text")]
            answer = "\n".join(text_chunks).strip()
            if answer:
                return AssistantReply(
                    text=answer,
                    mode="gemini",
                    model_used=model_name,
                )
        except Exception as exc:
            last_error = f"Connection error ({type(exc).__name__})."

    raise RuntimeError(last_error)


def _fmt_num(val: Any, spec: str = ".2f", default: str = "N/A") -> str:
    if isinstance(val, (int, float)) and val == val:
        return format(val, spec)
    return default


def _detect_mentioned_company(q: str) -> str | None:
    if "reliance" in q:
        return "RELIANCE.NS"
    if "tcs" in q or "tata consultancy" in q:
        return "TCS.NS"
    if "infosys" in q or "infy" in q:
        return "INFY.NS"
    if "bajaj" in q or "bajfinance" in q:
        return "BAJFINANCE.NS"
    return None


def generate_local_grounded_reply(question: str, context: dict[str, Any]) -> str:
    """Produce a transparent, beginner-friendly response grounded in app state."""
    q = question.lower().strip()
    active_page = str(context.get("active_page") or "Home")
    active_stock = context.get("active_stock") or {}
    indicators = context.get("indicators") or {}
    risk = context.get("risk") or {}
    hybrid = context.get("hybrid_forecast") or {}
    rec = context.get("recommendation") or context.get("decision_support") or {}
    portfolio = context.get("portfolio") or {}

    symbol = active_stock.get("symbol")
    name = active_stock.get("name") or symbol
    currency = active_stock.get("currency", "₹")
    mentioned = _detect_mentioned_company(q)
    all_funds: dict[str, dict[str, Any]] = dict(context.get("all_fundamentals") or {})
    if not all_funds:
        try:
            from services.fundamentals import get_all_cached_fundamentals

            all_funds = get_all_cached_fundamentals()
        except Exception:
            all_funds = {}

    sections: list[str] = []

    # Difference between revenue and net profit (beginner education)
    if "revenue" in q and ("net profit" in q or "profit" in q) and ("difference" in q or "vs" in q):
        sections.append(
            "**Revenue vs. Net Profit (Simple Example)**\n"
            "- **Revenue (Top Line):** Total money a company earns from selling products or services before paying expenses.\n"
            "- **Net Profit (Bottom Line):** What is actually left *after* paying salaries, raw materials, rent, interest, and taxes.\n"
            "- A company can have huge revenue and still small profit if its costs or debt interest are high."
        )

    # Multi-company comparison table (e.g., "Compare TCS and Infosys")
    mentioned_list = [
        sym
        for key, sym in (
            ("reliance", "RELIANCE.NS"),
            ("tcs", "TCS.NS"),
            ("infosys", "INFY.NS"),
            ("infy", "INFY.NS"),
            ("bajaj", "BAJFINANCE.NS"),
        )
        if key in q
    ]
    mentioned_list = list(dict.fromkeys(mentioned_list))
    if ("compare" in q or "versus" in q or " vs " in q) and (len(mentioned_list) >= 2 or len(all_funds) >= 2):
        targets = mentioned_list if len(mentioned_list) >= 2 else ["RELIANCE.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"]
        table_lines = [
            "| Company | FY Period | Revenue (YoY) | Net Margin | D/E | ROE | Trend |",
            "|---|---|---|---|---|---|---|",
        ]
        for sym in targets:
            f = all_funds.get(sym)
            if not f:
                continue
            fcur = str(f.get("financial_currency", "INR"))
            rev = f"{_format_money(f.get('total_revenue'), fcur)} ({_fmt_pct(f.get('revenue_growth'))})"
            nm = f"{f['net_profit_margin']*100:.1f}%" if isinstance(f.get("net_profit_margin"), (int, float)) else "N/A"
            de = f"{f['debt_to_equity']:.2f}x" if isinstance(f.get("debt_to_equity"), (int, float)) else "N/A"
            roe = f"{f['roe']*100:.1f}%" if isinstance(f.get("roe"), (int, float)) else "N/A"
            table_lines.append(
                f"| **{sym}** | {f.get('annual_period_end', 'N/A')} ({fcur}) | {rev} | {nm} | {de} | {roe} | {f.get('performance_trend', 'N/A')} |"
            )
        if len(table_lines) > 2:
            sections.append(
                "**Side-by-Side Fundamental Comparison** *(Source: Yahoo Finance)*\n\n"
                + "\n".join(table_lines)
                + "\n\n*Note:* Financial statement currencies are shown per company (Infosys reports statements in **USD**). "
                "Don't pick a stock on one metric alone—weigh growth, margins, debt, and risk together."
            )

    # Personalized "Where should I invest ₹X?" decision support
    if "where should i invest" in q or ("invest" in q and ("₹" in q or "rs" in q or "10,000" in q or "10000" in q or "budget" in q)):
        intro = (
            "**How to Compare Options Responsibly (Decision Support — Not Guaranteed Advice)**\n"
            "Before deciding where to put your money, consider two key questions: **your investment horizon** "
            "(short-term vs. 3–5+ years) and **your risk tolerance** (steady vs. comfortable with swings). "
            "Diversifying across sectors usually reduces risk compared with putting everything into one stock."
        )
        rows = []
        for sym in ("RELIANCE.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"):
            f = all_funds.get(sym)
            if not f:
                continue
            rg = _fmt_pct(f.get("revenue_growth"))
            de = f"{f['debt_to_equity']:.2f}x" if isinstance(f.get("debt_to_equity"), (int, float)) else "N/A"
            roe = f"{f['roe']*100:.1f}%" if isinstance(f.get("roe"), (int, float)) else "N/A"
            rows.append(f"| **{sym}** | {rg} | {de} | {roe} | {f.get('performance_trend', 'N/A')} |")
        if rows:
            intro += (
                "\n\n| Stock | Rev Growth | D/E | ROE | Trend |\n|---|---|---|---|---|\n"
                + "\n".join(rows)
                + "\n\n- **Low-debt IT leaders:** TCS & Infosys carry very low debt and strong ROE.\n"
                "- **Diversified growth:** Reliance spans energy, Jio telecom, and retail.\n"
                "- **Higher-growth NBFC:** Bajaj Finance grows fastest but naturally carries higher leverage (debt is its lending inventory) and higher swing risk."
            )
        sections.append(intro)

    # Specific company profitability / financial health question
    target_fund_sym = mentioned or symbol
    if target_fund_sym and target_fund_sym in all_funds and any(
        k in q for k in ("profitable", "profit", "financial health", "healthy", "stable", "debt", "revenue", "eps", "roe", "cash flow", "results", "balance sheet")
    ):
        if not ("compare" in q and len(mentioned_list) >= 2):
            sections.append(_build_fundamental_snapshot(all_funds[target_fund_sym]))

    # Page / navigation guide
    if any(k in q for k in ("page", "step", "where am i", "how does this work", "guide")):
        sections.append(
            f"**You are viewing: {active_page}**\n"
            "Explore freely across **Home**, **Explore Stocks**, **Analysis**, **Forecast** "
            "(Random Forest + LSTM hybrid), **Risk Insights**, **Recommendations**, and **Portfolio**."
        )

    # Difference between Random Forest and LSTM
    if any(k in q for k in ("difference", "compare", "vs", "between")) and (
        "lstm" in q or "random forest" in q or "rf" in q
    ):
        sections.append(
            "**Random Forest vs. LSTM (in simple words)**\n"
            "- **Random Forest Regressor** learns patterns from many technical indicators (like moving averages, RSI, volatility, and recent returns) using an ensemble of decision trees.\n"
            "- **LSTM (Long Short-Term Memory)** is a neural network that reads the last 60 days of closing prices in sequence to learn time-based trends.\n"
            "- **Hybrid Ensemble** combines both using weights earned on a separate validation period—giving more weight to whichever model made smaller errors (lower RMSE)."
        )

    # How final hybrid prediction was calculated
    if any(k in q for k in ("how was", "calculated", "weight", "ensemble", "hybrid", "combine")):
        if hybrid.get("available"):
            w_rf = hybrid.get("rf_weight", 0.0)
            w_lstm = hybrid.get("lstm_weight", 0.0)
            sections.append(
                f"**How the Final Hybrid Forecast Was Calculated ({symbol})**\n"
                f"- Random Forest predicts **{currency}{_fmt_num(hybrid.get('rf_horizon_final'), ',.2f')}** "
                f"(weight **{w_rf * 100:.1f}%**)\n"
                f"- LSTM predicts **{currency}{_fmt_num(hybrid.get('lstm_horizon_final'), ',.2f')}** "
                f"(weight **{w_lstm * 100:.1f}%**)\n"
                f"- **Final Hybrid = ({w_rf:.3f} × RF) + ({w_lstm:.3f} × LSTM) = "
                f"{currency}{_fmt_num(hybrid.get('hybrid_horizon_final'), ',.2f')}**\n"
                "Weights are calculated automatically from validation RMSE (inverse-RMSE weighting), with zero arbitrary guesswork."
            )
        else:
            sections.append(
                "StockScope combines **Random Forest** and **LSTM** using validation-based inverse-RMSE weights: "
                "whichever model had lower error on the validation split receives a higher weight. "
                "Select one of the 4 supported companies to see its exact weights."
            )

    # MAE / RMSE / R2 explanations
    if any(k in q for k in ("mae", "rmse", "r2", "r²", "metric", "accuracy", "error")):
        metric_text = (
            "**What MAE, RMSE, and R² Mean (Simple Guide)**\n"
            "- **MAE (Mean Absolute Error):** Average rupees off between predicted and actual price. Lower is better.\n"
            "- **RMSE (Root Mean Squared Error):** Like MAE, but penalizes big mistakes more heavily. Lower is better.\n"
            "- **R² (R-Squared):** How closely predictions follow actual price moves (closer to 1.0 is better; negative means worse than a flat average)."
        )
        hm = hybrid.get("hybrid_metrics") or {}
        if hm:
            metric_text += (
                f"\n\n**{symbol} Untouched Test Results (Hybrid):** "
                f"MAE **{currency}{_fmt_num(hm.get('mae'), ',.2f')}**, "
                f"RMSE **{currency}{_fmt_num(hm.get('rmse'), ',.2f')}**, "
                f"R² **{_fmt_num(hm.get('r2'), '.3f')}**."
            )
        sections.append(metric_text)

    # Graph / chart explanations
    if any(k in q for k in ("graph", "chart", "plot", "candlestick", "line")):
        if symbol:
            latest = active_stock.get("latest_close")
            chg = active_stock.get("day_change_pct")
            sections.append(
                f"**Simple Guide to the {symbol} Charts**\n"
                f"- **Historical Price Chart:** Shows actual past closing prices (latest: **{currency}{_fmt_num(latest, ',.2f')}**, "
                f"**{_fmt_num(chg, '+.2f')}%** on the latest day). Rising neon green sections mean gains; red means drops.\n"
                "- **Volume Bars:** Show how many shares traded each day—taller bars mean stronger market interest.\n"
                "- **Forecast Chart:** Shows solid actual history followed by dashed model projections (Random Forest, LSTM, and Final Hybrid). Remember: past prices are real; future lines are estimates."
            )
        else:
            sections.append(
                "Once you pick a company, the price chart shows real historical prices (neon green for upward moves, red for downward moves), "
                "and the forecast chart compares Random Forest, LSTM, and Final Hybrid projections."
            )

    # Performance & predicted price
    if any(k in q for k in ("performing", "doing well", "good stock", "predicted price", "forecast", "predict", "target", "mean")):
        if symbol and (hybrid.get("available") or active_stock.get("latest_close") is not None):
            lines = [f"**{name} ({symbol}) Snapshot**"]
            if active_stock.get("latest_close") is not None:
                lines.append(
                    f"- **Actual Latest Price** (as of {active_stock.get('as_of_date', 'N/A')}): "
                    f"**{currency}{_fmt_num(active_stock.get('latest_close'), ',.2f')}** "
                    f"({_fmt_num(active_stock.get('day_change_pct'), '+.2f')}% vs previous close)"
                )
            if hybrid.get("available"):
                h_days = hybrid.get("horizon_days", 10)
                exp_pct = (
                    (hybrid["hybrid_horizon_final"] / active_stock["latest_close"] - 1.0) * 100.0
                    if active_stock.get("latest_close")
                    else None
                )
                lines.append(
                    f"- **AI Forecast ({h_days} business days ahead — estimate, not guaranteed):**\n"
                    f"  - Random Forest: **{currency}{_fmt_num(hybrid.get('rf_horizon_final'), ',.2f')}**\n"
                    f"  - LSTM: **{currency}{_fmt_num(hybrid.get('lstm_horizon_final'), ',.2f')}**\n"
                    f"  - **Final Hybrid:** **{currency}{_fmt_num(hybrid.get('hybrid_horizon_final'), ',.2f')}** "
                    f"({_fmt_num(exp_pct, '+.2f')}% vs latest close)"
                )
            sections.append("\n".join(lines))
        elif mentioned:
            sections.append(
                f"To see prices and hybrid Random Forest + LSTM forecasts for **{mentioned}**, "
                "open **Explore Stocks** and select it. Each supported company has its own isolated trained models."
            )

    # Recommendation explanation
    if any(k in q for k in ("buy", "sell", "hold", "recommend", "why did")):
        if rec.get("recommendation"):
            sections.append(
                f"**Why StockScope Shows {rec.get('recommendation')} for {symbol}**\n"
                f"- {rec.get('explanation', 'Combined hybrid forecast trend and risk profile.')}\n"
                f"- Current Reference Price: **{currency}{_fmt_num(rec.get('reference_price', active_stock.get('latest_close')), ',.2f')}** | "
                f"Hybrid Predicted: **{currency}{_fmt_num(rec.get('predicted_price', hybrid.get('hybrid_horizon_final')), ',.2f')}**\n"
                f"- Risk Level: **{rec.get('risk_level', risk.get('risk_level', 'N/A'))}**\n"
                "_This is decision-support analysis only, never guaranteed investment advice._"
            )
        else:
            sections.append(
                "Select a company first so StockScope can combine its real hybrid Random Forest + LSTM forecast "
                "with its historical volatility risk to produce a transparent BUY, HOLD, or SELL explanation."
            )

    # Risk analysis
    if any(k in q for k in ("risk", "risky", "volatile", "volatility", "safe", "drawdown")):
        if symbol and risk:
            level = risk.get("risk_level", "N/A")
            vol = risk.get("recent_annualized_volatility")
            dd = risk.get("maximum_drawdown")
            sections.append(
                f"**Is {symbol} Risky?**\n"
                f"- Risk Band: **{level}**\n"
                f"- Recent 20-Day Annualized Volatility: **{_fmt_num(vol * 100 if isinstance(vol, (int, float)) else None, '.1f')}%** "
                "(<20% Lower, 20–40% Moderate, ≥40% Higher)\n"
                f"- Largest Historical Drop (Max Drawdown): **{_fmt_num(dd * 100 if isinstance(dd, (int, float)) else None, '.1f')}%**\n"
                "Higher volatility means bigger daily price swings—both up and down."
            )
        else:
            sections.append(
                "StockScope classifies risk from real historical volatility: **Lower** (<20% annualized), "
                "**Moderate** (20–40%), and **Higher** (≥40%), along with the maximum observed drawdown."
            )

    # Legacy pretrained model compatibility note (preserves Phase 1 callers)
    pretrained = context.get("pretrained_models") or {}
    if pretrained and pretrained.get("is_ticker_compatible") is False and (
        "pretrained" in q or "unavailable" in q or "model" in q
    ):
        sections.append(
            f"**Pretrained Model Scope ({symbol or 'Selected Ticker'})**\n"
            "Legacy saved next-day pretrained artifacts were trained exclusively on **RELIANCE.NS**, "
            "while StockScope's new **Hybrid Random Forest + LSTM** ensemble has separate isolated models "
            "trained for **RELIANCE.NS**, **TCS.NS**, **INFY.NS**, and **BAJFINANCE.NS**."
        )

    # Technical indicators
    if any(k in q for k in ("rsi", "macd", "sma", "ema", "bollinger", "indicator", "technical")):
        if symbol and indicators:
            rsi = indicators.get("rsi_14")
            macd = indicators.get("macd")
            macd_sig = indicators.get("macd_signal")
            sma20 = indicators.get("sma_20")
            sma50 = indicators.get("sma_50")
            rsi_state = (
                "not yet available"
                if not isinstance(rsi, (int, float))
                else "oversold (<30)"
                if rsi < 30
                else "overbought (>70)"
                if rsi > 70
                else "neutral (30–70)"
            )
            sections.append(
                f"**{symbol} Key Indicators (Plain English)**\n"
                f"- **RSI-14:** **{_fmt_num(rsi, '.1f')}** ({rsi_state}) — measures recent buying vs selling momentum.\n"
                f"- **MACD:** **{_fmt_num(macd, '+.2f')}** vs Signal **{_fmt_num(macd_sig, '+.2f')}** — tracks trend direction.\n"
                f"- **20-Day vs 50-Day Average:** **{currency}{_fmt_num(sma20, ',.2f')}** vs **{currency}{_fmt_num(sma50, ',.2f')}**."
            )
        else:
            sections.append(
                "**Technical Indicators (Simple Guide)**\n"
                "- **RSI-14:** Momentum gauge (0–100); below 30 can signal oversold, above 70 overbought.\n"
                "- **MACD:** Compares short- and longer-term price momentum.\n"
                "- **SMA-20 / SMA-50:** Smooth average prices over the last 20 and 50 trading days."
            )

    # Portfolio questions
    if any(k in q for k in ("portfolio", "invested", "holding", "budget", "allocation", "p&l", "pnl", "profit", "loss")):
        if portfolio and portfolio.get("holdings_count", 0) > 0:
            sections.append(
                f"**Your Portfolio Summary ({portfolio.get('risk_preference', 'Moderate')} profile)**\n"
                f"- Total Invested: **{portfolio.get('total_invested_fmt', 'N/A')}**\n"
                f"- Current Value: **{portfolio.get('total_value_fmt', 'N/A')}**\n"
                f"- Profit / Loss: **{portfolio.get('unrealized_pnl_fmt', 'N/A')}** "
                f"({_fmt_num(portfolio.get('unrealized_pnl_pct'), '+.2f')}%)\n"
                f"- Remaining Budget: **{portfolio.get('remaining_budget_fmt', 'N/A')}**"
            )
        else:
            sections.append(
                "You haven't added any holdings yet. Open **Portfolio** to enter your company, "
                "shares, purchase price, budget, and risk profile—it saves automatically to the local SQLite database."
            )

    if not sections:
        if symbol:
            sections.append(
                f"**{name} ({symbol}) Overview**\n"
                f"- Latest Actual Close: **{currency}{_fmt_num(active_stock.get('latest_close'), ',.2f')}** "
                f"({_fmt_num(active_stock.get('day_change_pct'), '+.2f')}%)\n"
                f"- Hybrid Forecast: **{currency}{_fmt_num(hybrid.get('hybrid_horizon_final'), ',.2f')}** | "
                f"Risk: **{risk.get('risk_level', 'N/A')}** | "
                f"Recommendation: **{rec.get('recommendation', 'Pending')}**\n\n"
                "Try asking: *\"Why did the AI recommend this?\"*, *\"How was the final prediction calculated?\"*, "
                "*\"What does MAE mean?\"*, or *\"Is this stock risky?\"*"
            )
        else:
            sections.append(
                "Hi! I can explain StockScope in simple language—company performance, **Random Forest vs LSTM**, "
                "hybrid forecasts, risk insights, **MAE / RMSE / R²**, BUY / HOLD / SELL recommendations, and your portfolio. "
                "Open **Explore Stocks** to choose **Reliance**, **TCS**, **Infosys**, or **Bajaj Finance**."
            )

    return "\n\n".join(sections) + (
        "\n\n_Educational analysis grounded in StockScope data. Forecasts are estimates, not guarantees._"
    )


def ask_stockscope_assistant(
    question: str,
    history: list[dict[str, str]],
    context: dict[str, Any],
) -> AssistantReply:
    """Answer user query via Gemini API when configured, or fall back locally."""
    cleaned = question.strip()
    if not cleaned:
        return AssistantReply(
            text="Ask a question about the selected stock, forecast, risk, recommendation, or portfolio.",
            mode="local_fallback",
        )

    api_key = resolve_gemini_api_key()
    if api_key:
        try:
            return _call_gemini_rest(api_key, cleaned, history, context)
        except Exception as exc:
            fallback = generate_local_grounded_reply(cleaned, context)
            return AssistantReply(
                text=fallback,
                mode="local_fallback",
                note=f"Gemini API unavailable ({exc}); answered using local StockScope analytics.",
            )

    return AssistantReply(
        text=generate_local_grounded_reply(cleaned, context),
        mode="local_fallback",
        note="Local Analytics Mode (set GEMINI_API_KEY in environment or .streamlit/secrets.toml for live Gemini AI).",
    )
