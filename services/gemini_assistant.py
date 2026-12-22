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
        + "You are also a natural, warm conversational assistant—respond naturally to greetings ('Hi', 'How are you?', 'What can you do?', 'Thank you', 'Goodbye'), "
        "explain general stock-market & financial concepts (shares, NSE/BSE, IPOs, dividends, mutual funds, P&L, diversification) in beginner-friendly language with examples, "
        "and answer reasonable general-knowledge questions outside StockScope helpfully rather than refusing. "
        "Use conversation history for follow-up questions (for example, if the user previously asked to compare TCS and Reliance and now asks 'Which has lower risk?', keep comparing TCS and Reliance). "
        "Act as a patient stock-market educator: use simple English, explain technical concepts step by step, "
        "give practical everyday examples (e.g. for P/E ratio, revenue vs net profit, volatility, MAE/RMSE/R², and portfolio P&L), "
        "and explain stock performance, charts, technical indicators (RSI, MACD, SMA, Bollinger Bands), "
        "Random Forest Regressor vs LSTM Neural Network, hybrid ensemble weighting, "
        "risk analysis, BUY/HOLD/SELL decision-support recommendations, the current step/page, "
        "and the user's portfolio in plain language. "
        "Use ONLY the grounded application state below. Never invent prices, ratios, predictions, or confidence scores; "
        "if a metric or company detail is missing, explicitly admit that data is unavailable. "
        "NEVER respond with only a financial disclaimer or say 'I cannot provide financial advice' without answering the question first. "
        "Always answer the user's question directly first using real StockScope data (historical performance, fundamentals, revenue/profit trends, risk/volatility, 10-day model forecasts, strengths & weaknesses), give a balanced conclusion by investor priority, and put only a short 1-sentence disclaimer at the end. "
        "When a user asks about 5-year price range, highest/lowest historical price, trading sessions, or 5-year historical performance: "
        "use the EXACT dashboard fields from 'active_stock' or 'companies_comparison_data' "
        "(history_start_date, history_end_date, session_count, period_low, period_high, first_close, latest_close, total_return_pct, annualized_return_pct). "
        "Explain that period_low and period_high come from historical daily High/Low prices (not a future prediction), while percentage return is calculated from first_close to latest_close. "
        "Always clearly distinguish historical 5-year performance, current price, short-term 10-day ML forecasts, and future 5-year uncertainty. "
        "CRITICAL COMPARISON & 5-YEAR RULES: "
        "When a question compares companies, asks which to buy, or asks about multi-year/5-year returns: "
        "(1) Use the retrieved 'companies_comparison_data' for EVERY mentioned company (never mix up or invent data). "
        "(2) StockScope's Random Forest + LSTM models ONLY forecast 10 business days ahead—NEVER extrapolate them into 5-year price targets or profit percentages. "
        "(3) Explicitly distinguish historical performance (1Y/5Y) from short-term 10-day forecasts, and note if data is insufficient to determine who will outperform over 5 years. "
        "(4) Structure comparative answers in 7 clear parts: "
        "1. Short direct response, "
        "2. Company comparison table, "
        "3. Growth opportunities for each company, "
        "4. Risks associated with each company, "
        "5. Model forecast comparison (if available, noting the 10-day horizon), "
        "6. Final reasoned conclusion, "
        "7. Clear uncertainty and investment-risk disclaimer. "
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
        "generationConfig": {"temperature": 0.25, "maxOutputTokens": 2048},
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


_SUPPORTED_SYMBOLS: tuple[str, ...] = (
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "BAJFINANCE.NS",
)

_COMPANY_BUSINESS_DRIVERS: dict[str, tuple[str, str]] = {
    "RELIANCE.NS": (
        "Diversified growth across Jio telecom/digital services, Reliance Retail expansion, and O2C/new-energy investments.",
        "Capital-intensive expansion, refining/petrochemical margin cycles, and higher consolidated debt than pure-play IT peers.",
    ),
    "TCS.NS": (
        "Global enterprise IT, cloud migration, and AI consulting contracts with strong operating margins, high ROE, and minimal debt.",
        "Sensitivity to US/European enterprise IT spending slowdowns and currency fluctuations.",
    ),
    "INFY.NS": (
        "Digital transformation, cloud, and AI platform deals with strong return ratios and a cash-generative, low-debt balance sheet.",
        "Discretionary IT budget pauses in North America/Europe and intense global pricing competition.",
    ),
    "BAJFINANCE.NS": (
        "Rapid retail/consumer credit expansion, digital lending cross-sell, and strong AUM/revenue growth in India's NBFC sector.",
        "Higher structural leverage (borrowing is core lending inventory), credit/NPA cycles, and sensitivity to RBI interest rates.",
    ),
}


def _detect_mentioned_companies(q: str) -> list[str]:
    hits = [
        sym
        for key, sym in (
            ("reliance", "RELIANCE.NS"),
            ("tcs", "TCS.NS"),
            ("tata consultancy", "TCS.NS"),
            ("infosys", "INFY.NS"),
            ("infy", "INFY.NS"),
            ("bajaj", "BAJFINANCE.NS"),
            ("bajfinance", "BAJFINANCE.NS"),
        )
        if key in q
    ]
    return list(dict.fromkeys(hits))


def _detect_mentioned_company(q: str) -> str | None:
    hits = _detect_mentioned_companies(q)
    return hits[0] if hits else None


def _is_comparison_question(q: str, mentioned_list: list[str]) -> bool:
    if len(mentioned_list) >= 2:
        return True
    if len(mentioned_list) == 1 and any(tok in q for tok in ("what if i invest", "invest ₹", "invest rs")):
        return False
    comp_phrases = (
        "compare",
        "comparison",
        "versus",
        " vs ",
        "which company",
        "which stock",
        "which is better",
        "better growth",
        "growth potential",
        "lower risk",
        "higher risk",
        "less risky",
        "more profitable",
        "better profitability",
        "more stable",
        "long-term investment",
        "conservative investor",
        "where should i invest",
        "maximum profit",
        "higher return",
        "these companies",
        "all four",
        "4 companies",
    )
    if any(p in q for p in comp_phrases):
        return True
    if "invest" in q and any(tok in q for tok in ("₹", "rs", "50,000", "50000", "10,000", "10000", "budget")):
        return True
    return False


def build_multi_company_snapshot(symbols: list[str] | None = None) -> dict[str, dict[str, Any]]:
    """Retrieve real historical prices, returns, risk, RF+LSTM forecasts, and fundamentals for supported companies."""
    targets = list(dict.fromkeys(symbols or list(_SUPPORTED_SYMBOLS)))
    try:
        from services.fundamentals import get_all_cached_fundamentals

        all_funds = get_all_cached_fundamentals()
    except Exception:
        all_funds = {}

    from datetime import date, timedelta
    import pandas as pd

    from risk_prediction import analyze_risk
    from services.analysis_pipeline import compute_quote_snapshot
    from services.companies import get_company_profile
    from services.database import load_historical_prices
    from services.hybrid_forecasting import has_trained_hybrid_models, run_company_hybrid_forecast

    cutoff_ts = pd.Timestamp(date.today() - timedelta(days=5 * 365))
    out: dict[str, dict[str, Any]] = {}
    for sym in targets:
        if sym not in _SUPPORTED_SYMBOLS:
            continue
        profile = get_company_profile(sym)
        entry: dict[str, Any] = {
            "symbol": sym,
            "name": profile.name,
            "sector": profile.sector,
            "currency": profile.currency,
        }
        try:
            df_full = load_historical_prices(sym)
            df = df_full.loc[df_full.index >= cutoff_ts] if (df_full is not None and not df_full.empty) else df_full
            if df is not None and df.empty and df_full is not None and not df_full.empty:
                df = df_full
        except Exception:
            df = None

        if df is not None and not df.empty:
            snap_q = compute_quote_snapshot(sym, df, profile=profile)
            close = df["Close"].astype(float)
            latest = snap_q.latest_close
            first_close = float(close.iloc[0])
            total_ret = ((latest / first_close) - 1.0) * 100.0 if first_close else 0.0
            span_years = max(
                (pd.Timestamp(df.index[-1]) - pd.Timestamp(df.index[0])).days / 365.25,
                1e-6,
            )
            cagr = (((latest / first_close) ** (1.0 / span_years)) - 1.0) * 100.0 if first_close > 0 else 0.0

            entry["latest_close"] = round(latest, 2)
            entry["as_of_date"] = str(snap_q.as_of_date)
            entry["history_start_date"] = str(pd.Timestamp(df.index[0]).date())
            entry["history_end_date"] = str(snap_q.as_of_date)
            entry["session_count"] = snap_q.session_count
            entry["period_low"] = round(snap_q.period_low, 2)
            entry["period_high"] = round(snap_q.period_high, 2)
            entry["first_close"] = round(first_close, 2)
            entry["total_return_pct"] = round(total_ret, 2)
            entry["return_full_history_pct"] = round(total_ret, 2)
            entry["annualized_return_pct"] = round(cagr, 2)
            entry["day_change_pct"] = round(snap_q.day_change_pct, 2)
            if len(close) >= 252:
                base_1y = float(close.iloc[-252])
                entry["return_1y_pct"] = round(((latest / base_1y) - 1.0) * 100.0, 2) if base_1y else None
            try:
                r = analyze_risk(close)
                entry["risk"] = {
                    "risk_level": r.get("risk_level"),
                    "annualized_volatility_pct": round(float(r.get("recent_annualized_volatility", 0.0)) * 100.0, 2),
                    "max_drawdown_pct": round(float(r.get("maximum_drawdown", 0.0)) * 100.0, 2),
                }
            except Exception:
                entry["risk"] = {}

            if has_trained_hybrid_models(sym) and len(df) >= 65:
                try:
                    hyb = run_company_hybrid_forecast(sym, df, horizon_days=10)
                    if hyb.available:
                        exp_pct = ((hyb.hybrid_horizon_final / latest) - 1.0) * 100.0 if latest else 0.0
                        entry["forecast_10d"] = {
                            "horizon_days": hyb.horizon_days,
                            "rf_horizon_final": round(hyb.rf_horizon_final, 2),
                            "lstm_horizon_final": round(hyb.lstm_horizon_final, 2),
                            "hybrid_horizon_final": round(hyb.hybrid_horizon_final, 2),
                            "expected_change_pct": round(exp_pct, 2),
                            "rf_weight": round(hyb.rf_weight, 4),
                            "lstm_weight": round(hyb.lstm_weight, 4),
                            "hybrid_mae": round(float(hyb.hybrid_metrics.get("mae", 0.0)), 2),
                            "hybrid_rmse": round(float(hyb.hybrid_metrics.get("rmse", 0.0)), 2),
                            "hybrid_r2": round(float(hyb.hybrid_metrics.get("r2", 0.0)), 3),
                        }
                except Exception:
                    pass

        if sym in all_funds:
            entry["fundamentals"] = all_funds[sym]
        out[sym] = entry
    return out


def _infer_companies_from_history(
    question: str,
    history: list[dict[str, str]] | None,
) -> list[str]:
    """Detect companies in current question, or inherit from recent conversation turns on follow-ups."""
    q = question.lower().strip()
    direct = _detect_mentioned_companies(q)
    if direct:
        return direct
    if not history:
        return []
    follow_up_cues = (
        "which",
        "lower risk",
        "higher risk",
        "volatility",
        "more profitable",
        "five-year",
        "five year",
        "5-year",
        "5 year",
        "price range",
        "highest",
        "lowest",
        "trading session",
        "sessions",
        "historically",
        "growth",
        "better",
        "them",
        "both",
        "these",
        "those",
        "what about",
        "how about",
        "that stock",
        "its ",
        "compare",
    )
    if any(cue in q for cue in follow_up_cues):
        recent = list(reversed(history[-8:]))
        for turn in [t for t in recent if t.get("role") == "user"] + [t for t in recent if t.get("role") != "user"]:
            content = str(turn.get("content", "")).lower()
            found = _detect_mentioned_companies(content)
            if found:
                return found
    return []


def _enrich_context_for_question(
    question: str,
    context: dict[str, Any],
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """Attach multi-company historical, risk, forecast, and fundamental data when relevant."""
    q = question.lower().strip()
    mentioned = _infer_companies_from_history(q, history)
    needs_models_or_stocks = (
        _is_comparison_question(q, mentioned)
        or bool(mentioned)
        or any(
            k in q
            for k in (
                "accuracy",
                "mae",
                "rmse",
                "r2",
                "r²",
                "model",
                "volatility",
                "profitable",
                "price range",
                "highest",
                "lowest",
                "trading session",
                "sessions",
                "five year",
                "five-year",
                "5 year",
                "5-year",
                "historically",
            )
        )
    )
    if not needs_models_or_stocks:
        return context

    enriched = dict(context)
    if mentioned:
        enriched["conversation_focus_companies"] = mentioned
    existing = dict(enriched.get("companies_comparison_data") or {})
    targets = mentioned if len(mentioned) >= 2 else (mentioned if len(mentioned) == 1 else list(_SUPPORTED_SYMBOLS))
    if _is_comparison_question(q, mentioned) and len(targets) < 2:
        targets = list(_SUPPORTED_SYMBOLS)
    missing = [s for s in targets if s not in existing]
    if missing:
        try:
            fetched = build_multi_company_snapshot(missing)
            existing.update(fetched)
        except Exception:
            pass
    if existing:
        enriched["companies_comparison_data"] = existing
    return enriched


def _build_structured_comparison_reply(
    question: str,
    targets: list[str],
    snapshots: dict[str, dict[str, Any]],
    all_funds: dict[str, dict[str, Any]],
) -> str:
    """Build the 7-part structured comparative answer using real StockScope DB & model data."""
    q = question.lower()
    is_five_year = any(k in q for k in ("5 year", "five year", "five-year", "5-year", "next five", "long term", "long-term"))
    is_profit_q = any(k in q for k in ("more profitable", "profitability", "profit margin", "roe"))
    is_risk_q = any(k in q for k in ("lower risk", "less risky", "conservative", "risk"))
    is_growth_q = any(k in q for k in ("growth potential", "better growth", "faster"))

    valid_targets = [s for s in targets if s in snapshots or s in all_funds] or list(_SUPPORTED_SYMBOLS)
    names_str = ", ".join(s.replace(".NS", "") for s in valid_targets)

    # Identify real leaders from retrieved data (only where data exists)
    vol_pairs = [
        (s, snapshots[s]["risk"]["annualized_volatility_pct"])
        for s in valid_targets
        if isinstance((snapshots.get(s) or {}).get("risk", {}).get("annualized_volatility_pct"), (int, float))
    ]
    lowest_vol = min(vol_pairs, key=lambda x: x[1]) if vol_pairs else None
    highest_vol = max(vol_pairs, key=lambda x: x[1]) if vol_pairs else None
    is_higher_risk_q = "higher risk" in q or "more risky" in q or "riskier" in q

    margin_pairs = [
        (s, (all_funds.get(s) or snapshots.get(s, {}).get("fundamentals") or {})["net_profit_margin"] * 100.0)
        for s in valid_targets
        if isinstance((all_funds.get(s) or snapshots.get(s, {}).get("fundamentals") or {}).get("net_profit_margin"), (int, float))
    ]
    highest_margin = max(margin_pairs, key=lambda x: x[1]) if margin_pairs else None

    rev_g_pairs = [
        (s, (all_funds.get(s) or snapshots.get(s, {}).get("fundamentals") or {})["revenue_growth"] * 100.0)
        for s in valid_targets
        if isinstance((all_funds.get(s) or snapshots.get(s, {}).get("fundamentals") or {}).get("revenue_growth"), (int, float))
    ]
    highest_rev_g = max(rev_g_pairs, key=lambda x: x[1]) if rev_g_pairs else None

    # 1. Short direct response
    direct_parts: list[str] = [f"### 1. Short Direct Response\nComparing **{names_str}** using StockScope's verified SQLite market history, fundamentals, and 10-day hybrid models:"]
    if is_five_year:
        direct_parts.append(
            "No model—including StockScope's Random Forest and LSTM—can guarantee or accurately predict which stock will deliver **maximum profit over the next 5 years**. "
            "StockScope's trained ML models only forecast **10 business days ahead**, so a 5-year decision must rely on business fundamentals, profitability, balance-sheet debt, and realized risk rather than short-term price targets."
        )
    if is_profit_q and highest_margin:
        direct_parts.append(
            f"On reported net profit margin, **{highest_margin[0].replace('.NS', '')}** leads the compared group at **{highest_margin[1]:.1f}%**."
        )
    if is_risk_q and is_higher_risk_q and highest_vol:
        direct_parts.append(
            f"On recent 20-day realized volatility, **{highest_vol[0].replace('.NS', '')}** shows the highest price volatility (**{highest_vol[1]:.1f}%** annualized)."
        )
    elif is_risk_q and lowest_vol:
        direct_parts.append(
            f"On recent 20-day realized volatility, **{lowest_vol[0].replace('.NS', '')}** shows the lowest price volatility (**{lowest_vol[1]:.1f}%** annualized)."
        )
    if is_growth_q and highest_rev_g:
        direct_parts.append(
            f"On latest reported annual revenue growth, **{highest_rev_g[0].replace('.NS', '')}** leads at **{highest_rev_g[1]:+.1f}%** YoY."
        )
    if not (is_five_year or is_profit_q or is_risk_q or is_growth_q):
        direct_parts.append(
            "Each company fits a different investor profile—balancing steadier profitability & low debt (IT) against diversified scale (Reliance) or higher-growth lending (Bajaj Finance)."
        )

    # 2. Company comparison table
    table_lines = [
        "| Company | Latest Close (Date) | 5Y Range (Low–High) | Sessions | 5Y Return (CAGR) | 1Y Return | Volatility (Risk) | Net Margin | ROE | D/E |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    missing_notes: list[str] = []
    for sym in valid_targets:
        snap = snapshots.get(sym, {})
        f = all_funds.get(sym) or snap.get("fundamentals") or {}
        close_s = f"₹{snap['latest_close']:,.2f} ({snap.get('as_of_date', 'N/A')})" if snap.get("latest_close") is not None else "N/A"
        rng_s = (
            f"₹{snap['period_low']:,.0f}–₹{snap['period_high']:,.0f}"
            if snap.get("period_low") is not None and snap.get("period_high") is not None
            else "N/A"
        )
        sess_s = f"{snap['session_count']:,}" if snap.get("session_count") is not None else "N/A"
        r5y = (
            f"{snap['total_return_pct']:+.2f}% ({snap.get('annualized_return_pct', 0):+.2f}%/yr)"
            if snap.get("total_return_pct") is not None
            else "N/A"
        )
        r1y = f"{snap['return_1y_pct']:+.2f}%" if snap.get("return_1y_pct") is not None else "N/A"
        risk_d = snap.get("risk") or {}
        vol_s = (
            f"{risk_d['annualized_volatility_pct']:.1f}% ({risk_d.get('risk_level', 'N/A')})"
            if risk_d.get("annualized_volatility_pct") is not None
            else "N/A"
        )
        nm = f"{f['net_profit_margin']*100:.1f}%" if isinstance(f.get("net_profit_margin"), (int, float)) else "N/A"
        roe = f"{f['roe']*100:.1f}%" if isinstance(f.get("roe"), (int, float)) else "N/A"
        de = f"{f['debt_to_equity']:.2f}x" if isinstance(f.get("debt_to_equity"), (int, float)) else "N/A"
        if not f:
            missing_notes.append(f"Fundamentals unavailable for {sym}.")
        table_lines.append(
            f"| **{sym}** | {close_s} | {rng_s} | {sess_s} | {r5y} | {r1y} | {vol_s} | {nm} | {roe} | {de} |"
        )

    sec_table = "### 2. Company Comparison Table\n" + "\n".join(table_lines)
    if missing_notes:
        sec_table += "\n\n*Missing data note:* " + " ".join(missing_notes)

    # 3. Growth opportunities & 4. Risks
    growth_lines = ["### 3. Growth Opportunities"]
    risk_lines = ["### 4. Key Risks"]
    for sym in valid_targets:
        g_txt, r_txt = _COMPANY_BUSINESS_DRIVERS.get(
            sym, ("Sector and earnings expansion.", "Market and execution volatility.")
        )
        growth_lines.append(f"- **{sym}:** {g_txt}")
        dd = (snapshots.get(sym) or {}).get("risk", {}).get("max_drawdown_pct")
        dd_note = f" (Historical max drawdown: **{dd:.1f}%**.)" if isinstance(dd, (int, float)) else ""
        risk_lines.append(f"- **{sym}:** {r_txt}{dd_note}")

    # 5. Model forecast comparison (10D only)
    fc_lines = [
        "### 5. Short-Term Model Forecast Comparison *(10 Business Days Ahead Only — Not a 5-Year Forecast)*",
        "| Company | Random Forest (10D) | LSTM (10D) | Hybrid Ensemble (10D) | Est. Move | Hybrid Test RMSE / R² |",
        "|---|---|---|---|---|---|",
    ]
    has_any_fc = False
    for sym in valid_targets:
        fc = (snapshots.get(sym) or {}).get("forecast_10d")
        if not fc:
            fc_lines.append(f"| **{sym}** | Unavailable | Unavailable | Unavailable | N/A | N/A |")
            continue
        has_any_fc = True
        fc_lines.append(
            f"| **{sym}** | ₹{fc['rf_horizon_final']:,.2f} | ₹{fc['lstm_horizon_final']:,.2f} | "
            f"**₹{fc['hybrid_horizon_final']:,.2f}** | {fc['expected_change_pct']:+.2f}% | "
            f"₹{fc['hybrid_rmse']:,.2f} / {fc['hybrid_r2']:.3f} |"
        )
    sec_fc = "\n".join(fc_lines) if has_any_fc else "### 5. Model Forecast Comparison\nShort-term model forecasts are not currently available for these tickers."

    # 6. Final reasoned conclusion
    concl_parts = ["### 6. Reasoned Conclusion"]
    if lowest_vol:
        concl_parts.append(
            f"- **For lower volatility / conservative investors:** **{lowest_vol[0].replace('.NS', '')}** currently shows lower historical price swings (**{lowest_vol[1]:.1f}%** annualized volatility)."
        )
    if highest_margin:
        concl_parts.append(
            f"- **For profitability efficiency:** **{highest_margin[0].replace('.NS', '')}** leads on net profit margin (**{highest_margin[1]:.1f}%**)."
        )
    if highest_rev_g:
        concl_parts.append(
            f"- **For top-line revenue momentum:** **{highest_rev_g[0].replace('.NS', '')}** posted the fastest reported revenue growth (**{highest_rev_g[1]:+.1f}%** YoY)."
        )
    if any(tok in q for tok in ("₹", "50,000", "50000", "10,000", "10000", "invest")):
        concl_parts.append(
            "- **Practical allocation note:** Rather than putting an entire lump sum into a single stock, spreading capital across complementary sectors (e.g., an IT exporter + a diversified conglomerate or financial leader) reduces single-company risk."
        )
    if is_five_year:
        concl_parts.append(
            "- **5-Year Horizon Note:** Available historical prices and annual fundamentals are insufficient to guarantee who will win over 5 years—monitor quarterly earnings, debt trends, and sector demand before committing long-term capital."
        )

    # 7. Clear uncertainty & disclaimer
    sec_disc = (
        "### 7. Uncertainty & Investment-Risk Disclaimer\n"
        "Historical returns and 10-day Random Forest + LSTM forecasts are statistical estimates based solely on past data. "
        "They do not foresee future earnings surprises, policy changes, or market crashes, and this comparison is **educational decision support—not guaranteed financial advice**."
    )

    return "\n\n".join(
        [
            "\n".join(direct_parts),
            sec_table,
            "\n".join(growth_lines),
            "\n".join(risk_lines),
            sec_fc,
            "\n".join(concl_parts),
            sec_disc,
        ]
    )


def _handle_conversational_or_general_edu(q: str) -> str | None:
    """Handle greetings, casual chat, and general stock-market education cleanly in Local Mode."""
    cleaned = q.strip(" ?!.,").lower()
    if cleaned in ("hi", "hello", "hey", "good morning", "good afternoon", "good evening", "hii", "hlo"):
        return (
            "Hello! I'm **StockScope AI**, your financial research and market education assistant. "
            "You can ask me about stock-market basics, compare **Reliance, TCS, Infosys, and Bajaj Finance**, "
            "explore our **Random Forest + LSTM** forecasts, or check your portfolio. What would you like to explore?"
        )
    if "how are you" in cleaned:
        return (
            "I'm doing great, thank you for asking! I'm ready to help you understand stock concepts, "
            "compare companies, or walk through StockScope's forecasts and risk metrics."
        )
    if any(p in cleaned for p in ("what can you do", "who are you", "help me")):
        return (
            "I'm **StockScope AI**! Here is how I can help you:\n"
            "- **General Market Education:** Explain shares, NSE/BSE, IPOs, dividends, mutual funds, P/E, revenue vs. net profit, and risk.\n"
            "- **Company Analysis & Comparisons:** Compare **Reliance, TCS, Infosys, and Bajaj Finance** across real prices, fundamentals, volatility, and 10-day forecasts.\n"
            "- **AI Model Explanations:** Break down **Random Forest**, **LSTM**, hybrid weights, and real **MAE / RMSE / R²** test accuracy.\n"
            "- **Portfolio Insights:** Summarize your invested capital, current value, P&L, and diversification when signed in."
        )
    if any(p in cleaned for p in ("thank you", "thanks", "thx")):
        return "You're very welcome! Feel free to ask anytime if you'd like to compare stocks or check another question."
    if any(p in cleaned for p in ("goodbye", "bye", "see you")):
        return "Goodbye! Happy learning and researching with StockScope."
    if "tell me something interesting" in cleaned:
        return (
            "Here's an interesting investing & AI insight: **Compounding** means earning returns not just on your original money, "
            "but also on past gains—over long horizons, steady businesses often beat trying to time daily swings. "
            "In StockScope, we pair **Random Forest** (decision rules on indicators) with **LSTM** (sequence memory) so neither model relies on a single perspective alone!"
        )
    if "explain the stock market" in cleaned or "what is the stock market" in cleaned:
        return (
            "**The Stock Market (Simple Explanation)**\n"
            "Think of the stock market like an organized marketplace (such as **NSE** or **BSE** in India) where people buy and sell small ownership pieces—called **shares**—of public companies.\n"
            "- **Why companies list shares:** To raise money for expanding factories, technology, or services.\n"
            "- **Why investors buy shares:** To participate in a company's long-term growth through rising share prices or **dividends** (shared profits).\n"
            "- **Why prices move:** Every day, prices shift based on company earnings, news, interest rates, and buyer vs. seller demand."
        )
    if "what is one share" in cleaned or "what is a share" in cleaned or "shareholder" in cleaned:
        return (
            "**What Is One Share?**\n"
            "A **share** represents one small unit of ownership in a company. If a company is divided into 1,000 equal shares and you own 10 shares, you own **1%** of that company as a **shareholder**.\n"
            "*Example:* If TCS trades at ₹2,500 per share and you buy 1 share, you own one unit of TCS worth ₹2,500 at that market price."
        )
    if any(k in cleaned for k in ("nse", "bse")) and len(cleaned) < 60:
        return (
            "**NSE & BSE** are India's two primary stock exchanges where shares of public companies like Reliance, TCS, Infosys, and Bajaj Finance are bought and sold:\n"
            "- **NSE (National Stock Exchange):** Home to the Nifty 50 index (all `.NS` tickers in StockScope come from NSE).\n"
            "- **BSE (Bombay Stock Exchange):** Asia's oldest stock exchange, home to the Sensex."
        )
    if "ipo" in cleaned.split():
        return (
            "**What Is an IPO?**\n"
            "An **IPO (Initial Public Offering)** is when a private company sells its shares to the public on a stock exchange (like NSE/BSE) for the very first time to raise growth capital."
        )
    if "dividend" in cleaned:
        return (
            "**What Is a Dividend?**\n"
            "A **dividend** is a portion of a company's net profit paid out directly to shareholders (usually per share, e.g., ₹20 per share), rewarding them without needing to sell their stock."
        )
    if "mutual fund" in cleaned:
        return (
            "**What Is a Mutual Fund?**\n"
            "A **mutual fund** pools money from many investors and spreads it across dozens of stocks or bonds managed by a professional fund manager—offering built-in **diversification** for beginners."
        )
    if ("what is lstm" in cleaned or "explain lstm" in cleaned) and "random forest" not in cleaned:
        return (
            "**What Is LSTM (Long Short-Term Memory)?**\n"
            "LSTM is a type of **deep-learning neural network** built to read sequential data in chronological order.\n"
            "- In StockScope, each company's LSTM reads the past **60 trading days** of closing prices in sequence to learn multi-day trend patterns and predict future price movement."
        )
    if ("what is random forest" in cleaned or "explain random forest" in cleaned) and "lstm" not in cleaned:
        return (
            "**What Is Random Forest?**\n"
            "Random Forest is a machine-learning model that combines **hundreds of decision trees** and averages their predictions to reduce overfitting.\n"
            "- In StockScope, each company's Random Forest uses **14 technical indicators** (returns, moving-average gaps, 20-day volatility, RSI-14, and MACD) to estimate next-day return."
        )
    return None


def _build_single_stock_investment_reply(
    question: str,
    symbol: str,
    snap: dict[str, Any],
    all_funds: dict[str, dict[str, Any]],
) -> str:
    """Answer 'What if I invest ₹X in <company>?' with real price math, history, fundamentals, risk, and 10D forecast."""
    import re

    m = re.search(r"(?:₹|rs\.?\s*)([\d,]+(?:\.\d+)?)", question, re.IGNORECASE)
    amount = float(m.group(1).replace(",", "")) if m else 10000.0
    latest = snap.get("latest_close")
    as_of = snap.get("as_of_date", "N/A")
    shares_est = (amount / latest) if isinstance(latest, (int, float)) and latest > 0 else None
    r1y = snap.get("return_1y_pct")
    risk_d = snap.get("risk") or {}
    fc = snap.get("forecast_10d") or {}
    f = all_funds.get(symbol) or snap.get("fundamentals") or {}
    strength, weakness = _COMPANY_BUSINESS_DRIVERS.get(symbol, ("Established market position.", "Market volatility."))

    lines = [
        f"### What Investing ₹{amount:,.0f} in **{symbol}** Looks Like Today",
        (
            f"At **{symbol}**'s latest available close of **₹{latest:,.2f}** (as of {as_of}), **₹{amount:,.0f}** would buy approximately "
            f"**{shares_est:.2f} shares** (in live Indian equity markets, shares are bought in whole units, so ~{int(shares_est)} shares)."
            if shares_est is not None
            else f"Latest closing price for **{symbol}** is currently unavailable."
        ),
    ]
    if r1y is not None:
        hist_val = amount * (1.0 + r1y / 100.0)
        lines.append(
            f"- **Historical Context (1-Year Return: {r1y:+.2f}%):** Hypothetically, ₹{amount:,.0f} invested 1 year ago would be worth ~**₹{hist_val:,.0f}** today (past performance does not repeat automatically)."
        )
    if f:
        fcur = str(f.get("financial_currency", "INR"))
        lines.append(
            f"- **Fundamentals (FY {f.get('annual_period_end', 'N/A')}, {fcur}):** Revenue growth **{_fmt_pct(f.get('revenue_growth'))}**, "
            f"Net Profit Margin **{_fmt_num(f.get('net_profit_margin') * 100 if isinstance(f.get('net_profit_margin'), (int, float)) else None, '.1f')}%**, "
            f"ROE **{_fmt_num(f.get('roe') * 100 if isinstance(f.get('roe'), (int, float)) else None, '.1f')}%**, "
            f"Debt-to-Equity **{_fmt_num(f.get('debt_to_equity'), '.2f')}x**."
        )
    if risk_d:
        lines.append(
            f"- **Risk & Volatility:** Classified as **{risk_d.get('risk_level', 'N/A')}** risk "
            f"(20D annualized volatility **{risk_d.get('annualized_volatility_pct', 0):.1f}%**, max historical drawdown **{risk_d.get('max_drawdown_pct', 0):.1f}%**)."
        )
    if fc:
        est_val = amount * (1.0 + fc["expected_change_pct"] / 100.0)
        lines.append(
            f"- **Short-Term 10-Day AI Forecast (Estimate Only):** Hybrid model projects **₹{fc['hybrid_horizon_final']:,.2f}** "
            f"(**{fc['expected_change_pct']:+.2f}%** -> ~**₹{est_val:,.0f}** on ₹{amount:,.0f}; RF ₹{fc['rf_horizon_final']:,.2f}, LSTM ₹{fc['lstm_horizon_final']:,.2f}). "
            "Remember: this is only a 10-business-day statistical estimate, not a long-term or guaranteed return."
        )
    lines.append(f"- **Key Strength:** {strength}")
    lines.append(f"- **Key Risk:** {weakness}")
    lines.append(
        "\n*Disclaimer: Educational decision support grounded in historical StockScope data, not guaranteed financial advice.*"
    )
    return "\n".join(lines)


def _build_single_company_5y_history_reply(
    symbol: str,
    snap: dict[str, Any],
    active_stock: dict[str, Any],
) -> str:
    """Explain the exact dashboard 5-year price range, trading sessions, and closing-price return."""
    src = snap if snap.get("session_count") is not None else active_stock
    name = src.get("name") or symbol
    cur = src.get("currency", "₹")
    start_dt = src.get("history_start_date", "N/A")
    end_dt = src.get("history_end_date") or src.get("as_of_date", "N/A")
    sessions = src.get("session_count")
    p_low = src.get("period_low")
    p_high = src.get("period_high")
    first_c = src.get("first_close")
    latest_c = src.get("latest_close")
    tot_ret = src.get("total_return_pct")
    cagr = src.get("annualized_return_pct")
    risk_d = snap.get("risk") or {}
    fc = snap.get("forecast_10d") or {}

    if sessions is None or p_low is None or p_high is None:
        return (
            f"Historical 5-year range and session count for **{name} ({symbol})** are not currently loaded in this session. "
            "Open **Stock Analysis** for that company to load its 5-year market dataset from SQLite."
        )

    lines = [
        f"### {name} ({symbol}) — Historical 5-Year Performance",
        f"- **Data Period:** `{start_dt}` to `{end_dt}` (**{sessions:,} trading sessions**)",
        f"- **5-Year Price Range (Historical Daily High/Low):** **{cur}{p_low:,.2f} – {cur}{p_high:,.2f}** "
        f"(Lowest historical price: **{cur}{p_low:,.2f}**, Highest historical price: **{cur}{p_high:,.2f}**)",
    ]
    if first_c is not None and latest_c is not None and tot_ret is not None:
        lines.append(
            f"- **Closing-Price Return:** Moved from **{cur}{first_c:,.2f}** on `{start_dt}` to **{cur}{latest_c:,.2f}** on `{end_dt}` "
            f"(**{tot_ret:+.2f}%** total change, or **{cagr:+.2f}%** annualized CAGR)."
        )
    if risk_d:
        lines.append(
            f"- **Historical Risk & Volatility:** **{risk_d.get('risk_level', 'N/A')}** risk band "
            f"(20D annualized volatility **{risk_d.get('annualized_volatility_pct', 0):.1f}%**, max historical drawdown **{risk_d.get('max_drawdown_pct', 0):.1f}%**)."
        )
    if fc:
        lines.append(
            f"- **Current Short-Term AI Forecast (10 Business Days Ahead Only):** Hybrid model estimates "
            f"**{cur}{fc['hybrid_horizon_final']:,.2f}** (**{fc['expected_change_pct']:+.2f}%** vs. latest close; "
            f"RF {cur}{fc['rf_horizon_final']:,.2f}, LSTM {cur}{fc['lstm_horizon_final']:,.2f})."
        )
    lines.append(
        "\n**How to read this:** The 5-year range (`Low–High`) shows where the stock actually traded in the past—it is **not** a prediction that the stock will revisit its historical high or low. "
        "StockScope's ML models only forecast **10 business days ahead**, and future 5-year returns remain uncertain."
    )
    return "\n".join(lines)


def generate_local_grounded_reply(
    question: str,
    context: dict[str, Any],
    history: list[dict[str, str]] | None = None,
) -> str:
    """Produce a transparent, beginner-friendly response grounded in app state and conversation history."""
    context = _enrich_context_for_question(question, context, history=history)
    q = question.lower().strip()

    convo_reply = _handle_conversational_or_general_edu(q)
    if convo_reply is not None:
        return convo_reply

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
    mentioned_list = _infer_companies_from_history(q, history)
    mentioned = mentioned_list[0] if mentioned_list else None
    all_funds: dict[str, dict[str, Any]] = dict(context.get("all_fundamentals") or {})
    if not all_funds:
        try:
            from services.fundamentals import get_all_cached_fundamentals

            all_funds = get_all_cached_fundamentals()
        except Exception:
            all_funds = {}

    is_rf_vs_lstm = ("lstm" in q or "random forest" in q) and not mentioned_list
    if len(mentioned_list) == 1 and any(tok in q for tok in ("what if i invest", "invest ₹", "invest rs")):
        snapshots = dict(context.get("companies_comparison_data") or {})
        target_sym = mentioned_list[0]
        return _build_single_stock_investment_reply(question, target_sym, snapshots.get(target_sym) or {}, all_funds)
    if _is_comparison_question(q, mentioned_list) and not is_rf_vs_lstm:
        snapshots = dict(context.get("companies_comparison_data") or {})
        targets = mentioned_list if len(mentioned_list) >= 2 else list(_SUPPORTED_SYMBOLS)
        return _build_structured_comparison_reply(question, targets, snapshots, all_funds)

    is_history_range_q = any(
        k in q
        for k in (
            "price range",
            "five-year",
            "five year",
            "5-year",
            "5 year",
            "highest",
            "lowest",
            "trading session",
            "sessions",
            "historically",
            "last five years",
            "last 5 years",
            "over five years",
            "over 5 years",
        )
    )
    target_hist_sym = mentioned or symbol
    if is_history_range_q and target_hist_sym:
        snapshots = dict(context.get("companies_comparison_data") or {})
        return _build_single_company_5y_history_reply(
            target_hist_sym,
            snapshots.get(target_hist_sym) or {},
            active_stock if active_stock.get("symbol") == target_hist_sym else {},
        )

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
        else:
            comp_data = context.get("companies_comparison_data") or {}
            rows = []
            for sym in _SUPPORTED_SYMBOLS:
                fc = (comp_data.get(sym) or {}).get("forecast_10d")
                if fc:
                    rows.append(
                        f"| **{sym}** | ₹{fc['hybrid_mae']:,.2f} | ₹{fc['hybrid_rmse']:,.2f} | {fc['hybrid_r2']:.3f} |"
                    )
            if rows:
                metric_text += (
                    "\n\n**Saved Untouched Test-Set Accuracy (Hybrid Ensemble)**\n\n"
                    "| Company | MAE | RMSE | R² |\n|---|---|---|---|\n"
                    + "\n".join(rows)
                    + "\n\n*Note:* These metrics come from historical out-of-sample test splits; past backtest accuracy does not guarantee future performance."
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

    enriched_context = _enrich_context_for_question(cleaned, context, history=history)
    api_key = resolve_gemini_api_key()
    if api_key:
        try:
            gemini_reply = _call_gemini_rest(api_key, cleaned, history, enriched_context)
            low_txt = gemini_reply.text.lower()
            is_disclaimer_only = (
                len(gemini_reply.text.strip()) < 260
                and any(p in low_txt for p in ("cannot provide financial advice", "cannot recommend", "financial advisor", "cannot predict"))
            )
            if not is_disclaimer_only:
                return gemini_reply
        except Exception as exc:
            fallback = generate_local_grounded_reply(cleaned, enriched_context, history=history)
            return AssistantReply(
                text=fallback,
                mode="local_fallback",
                note=f"Gemini API unavailable ({exc}); answered using local StockScope analytics.",
            )

    return AssistantReply(
        text=generate_local_grounded_reply(cleaned, enriched_context, history=history),
        mode="local_fallback",
        note="Local Analytics Mode (set GEMINI_API_KEY in environment or .streamlit/secrets.toml for live Gemini AI).",
    )
