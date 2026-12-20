"""Fundamental financial health retrieval and SQLite caching for StockScope.

Uses Yahoo Finance (yfinance) for real reported financials, clearly preserving:
- Reporting period basis (annual FY vs trailing-twelve-month / latest reported)
- Source attribution & fetch date
- Honest None values when a metric is unavailable (never invents figures).
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import yfinance as yf

from data_collection import normalize_ticker
from services.database import (
    load_all_company_fundamentals,
    load_company_fundamentals,
    log_system_event,
    save_company_fundamentals,
)

SUPPORTED_FUNDAMENTAL_TICKERS: tuple[str, ...] = (
    "RELIANCE.NS",
    "TCS.NS",
    "INFY.NS",
    "BAJFINANCE.NS",
)


def _safe_float(val: Any) -> float | None:
    try:
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return None
        num = float(val)
        return num if pd.notna(num) else None
    except Exception:
        return None


def _row_two_latest(df: pd.DataFrame | None, candidates: tuple[str, ...]) -> tuple[float | None, float | None, str | None]:
    """Return (latest_value, prior_value, latest_period_date) from a yfinance statement."""
    if df is None or df.empty:
        return None, None, None
    cols = sorted(df.columns, reverse=True)
    for label in candidates:
        if label in df.index:
            series = pd.to_numeric(df.loc[label, cols], errors="coerce")
            latest = _safe_float(series.iloc[0]) if len(series) >= 1 else None
            prior = _safe_float(series.iloc[1]) if len(series) >= 2 else None
            period = pd.Timestamp(cols[0]).strftime("%Y-%m-%d") if len(cols) >= 1 else None
            if latest is not None:
                return latest, prior, period
    return None, None, None


def _pct_growth(latest: float | None, prior: float | None) -> float | None:
    if latest is None or prior is None or prior == 0:
        return None
    return (latest - prior) / abs(prior)


def _classify_trend(rev_growth: float | None, profit_growth: float | None) -> str:
    if rev_growth is None and profit_growth is None:
        return "Insufficient data"
    if rev_growth is not None and profit_growth is not None:
        if rev_growth > 0.02 and profit_growth > 0.02:
            return "Improving"
        if rev_growth < -0.02 and profit_growth < -0.02:
            return "Declining"
        return "Mixed"
    single = rev_growth if rev_growth is not None else profit_growth
    assert single is not None
    if single > 0.02:
        return "Improving"
    if single < -0.02:
        return "Declining"
    return "Mixed"


def fetch_company_fundamentals(symbol: str, *, save_to_db: bool = True) -> dict[str, Any]:
    """Fetch real financial health metrics from Yahoo Finance and cache in SQLite."""
    sym = normalize_ticker(symbol)
    ticker = yf.Ticker(sym)
    info: dict[str, Any] = {}
    try:
        raw_info = ticker.info
        if isinstance(raw_info, dict):
            info = raw_info
    except Exception:
        info = {}

    try:
        inc = ticker.income_stmt
    except Exception:
        inc = None
    try:
        bs = ticker.balance_sheet
    except Exception:
        bs = None
    try:
        cf = ticker.cashflow
    except Exception:
        cf = None

    ann_rev, prev_rev, inc_period = _row_two_latest(inc, ("Total Revenue", "Operating Revenue"))
    ann_np, prev_np, _ = _row_two_latest(inc, ("Net Income", "Net Income Common Stockholders"))
    ann_op, _, _ = _row_two_latest(inc, ("Operating Income", "EBIT"))
    bs_debt, _, bs_period = _row_two_latest(bs, ("Total Debt", "Long Term Debt And Capital Lease Obligation"))
    bs_equity, _, _ = _row_two_latest(bs, ("Stockholders Equity", "Total Equity Gross Minority Interest"))
    bs_assets, _, _ = _row_two_latest(bs, ("Total Assets",))
    cf_ocf, _, cf_period = _row_two_latest(cf, ("Operating Cash Flow", "Cash Flow From Continuing Operating Activities"))
    cf_fcf, _, _ = _row_two_latest(cf, ("Free Cash Flow",))

    # Prefer annual statement-based YoY growth when available; fall back to TTM info fields.
    rev_growth = _pct_growth(ann_rev, prev_rev)
    if rev_growth is None:
        rev_growth = _safe_float(info.get("revenueGrowth"))

    profit_growth = _pct_growth(ann_np, prev_np)
    if profit_growth is None:
        profit_growth = _safe_float(info.get("earningsGrowth"))

    total_revenue = ann_rev if ann_rev is not None else _safe_float(info.get("totalRevenue"))
    net_profit = ann_np if ann_np is not None else _safe_float(info.get("netIncomeToCommon"))
    eps = _safe_float(info.get("trailingEps"))
    operating_margin = (
        (ann_op / ann_rev)
        if (ann_op is not None and ann_rev not in (None, 0))
        else _safe_float(info.get("operatingMargins"))
    )
    net_profit_margin = (
        (ann_np / ann_rev)
        if (ann_np is not None and ann_rev not in (None, 0))
        else _safe_float(info.get("profitMargins"))
    )
    total_debt = bs_debt if bs_debt is not None else _safe_float(info.get("totalDebt"))

    # Yahoo's debtToEquity is expressed as a percentage (e.g., 45.2 -> 0.452x).
    if bs_debt is not None and bs_equity not in (None, 0):
        debt_to_equity: float | None = bs_debt / bs_equity
    else:
        raw_dte = _safe_float(info.get("debtToEquity"))
        debt_to_equity = (raw_dte / 100.0) if raw_dte is not None else None

    roe = _safe_float(info.get("returnOnEquity"))
    if roe is None and ann_np is not None and bs_equity not in (None, 0):
        roe = ann_np / bs_equity

    roa = _safe_float(info.get("returnOnAssets"))
    if roa is None and ann_np is not None and bs_assets not in (None, 0):
        roa = ann_np / bs_assets

    ocf = cf_ocf if cf_ocf is not None else _safe_float(info.get("operatingCashflow"))
    fcf = cf_fcf if cf_fcf is not None else _safe_float(info.get("freeCashflow"))

    fin_currency = str(info.get("financialCurrency") or ("INR" if sym.endswith((".NS", ".BO")) else "USD")).upper()
    fin_symbol = "₹" if fin_currency == "INR" else "$" if fin_currency == "USD" else f"{fin_currency} "

    payload: dict[str, Any] = {
        "symbol": sym,
        "name": str(info.get("longName") or info.get("shortName") or sym),
        "currency": "₹" if sym.endswith((".NS", ".BO")) else "$",
        "financial_currency": fin_currency,
        "financial_symbol": fin_symbol,
        "source": "Yahoo Finance (yfinance)",
        "annual_period_end": inc_period or bs_period or cf_period or "N/A",
        "period_basis": "Annual (income/balance/cashflow statements) with TTM fallback for EPS/ratios",
        "fetched_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        "total_revenue": total_revenue,
        "revenue_growth": rev_growth,
        "net_profit": net_profit,
        "net_profit_growth": profit_growth,
        "eps_ttm": eps,
        "operating_margin": operating_margin,
        "net_profit_margin": net_profit_margin,
        "total_debt": total_debt,
        "debt_to_equity": debt_to_equity,
        "roe": roe,
        "roa": roa,
        "operating_cash_flow": ocf,
        "free_cash_flow": fcf,
        "performance_trend": _classify_trend(rev_growth, profit_growth),
    }

    if save_to_db:
        try:
            save_company_fundamentals(sym, payload)
        except Exception as exc:
            log_system_event("WARNING", "fundamentals", f"Could not cache fundamentals for {sym}: {exc}")
    return payload


def get_cached_fundamentals(symbol: str) -> dict[str, Any] | None:
    return load_company_fundamentals(symbol)


def get_all_cached_fundamentals() -> dict[str, dict[str, Any]]:
    return load_all_company_fundamentals()


def format_money_compact(val: float | None, fin_currency: str = "INR") -> str:
    """Format large financial statement figures in Crores (INR) or Billions (USD/other)."""
    if val is None or pd.isna(val):
        return "N/A"
    cur = fin_currency.upper()
    if cur == "INR":
        return f"₹{val / 1e7:,.0f} Cr"
    if cur == "USD":
        return f"${val / 1e9:,.2f}B"
    return f"{cur} {val / 1e9:,.2f}B"


def format_inr_crore(val: float | None, currency: str = "₹") -> str:
    """Backward-compatible wrapper around format_money_compact."""
    return format_money_compact(val, "INR" if currency == "₹" else "USD")
