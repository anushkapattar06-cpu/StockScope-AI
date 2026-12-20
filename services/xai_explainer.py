"""Explainable AI (XAI) and Beginner-Friendly Financial Education helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from services.hybrid_forecasting import HYBRID_MODELS_DIR, RF_FEATURE_NAMES

METRIC_GUIDE: dict[str, dict[str, str]] = {
    "Latest Close": {
        "meaning": "The final price at which one share traded when the market closed on the most recent available trading day.",
        "example": "If Reliance's Latest Close is ₹1,250, buying 10 shares at that price costs ₹12,500.",
    },
    "Previous Close": {
        "meaning": "The closing price from the trading day right before the latest day—used as the baseline for Daily Change.",
        "example": "If Previous Close was ₹1,240 and Latest Close is ₹1,250, the stock gained ₹10 today.",
    },
    "Daily Change": {
        "meaning": "How much the stock price moved up (green) or down (red) compared with the Previous Close, shown in rupees and percent.",
        "example": "A +1.50% move on a ₹1,000 stock means the price rose by ₹15 in one session.",
    },
    "Trading Volume": {
        "meaning": "Total number of shares bought and sold during the day. Higher volume means more investors were actively trading.",
        "example": "If 8 million shares traded versus a usual 3 million, major news or earnings may be driving activity.",
    },
    "Market Capitalization": {
        "meaning": "Total market value of a company's shares (Share Price × Total Shares). It shows how large the business is.",
        "example": "Large-cap companies (₹1L+ Cr) are usually more established than smaller, newer companies.",
    },
    "P/E Ratio": {
        "meaning": "Price-to-Earnings ratio tells us how much investors are paying for every ₹1 of a company's annual earnings. It is one way to evaluate valuation, but should never be used alone.",
        "example": "A P/E of 25 means investors pay ₹25 for ₹1 of current annual profit per share.",
    },
    "Revenue": {
        "meaning": "Total money a company brings in from selling products or services before deducting any expenses (also called the 'top line').",
        "example": "If a store sells ₹10,000 worth of goods, its revenue is ₹10,000—even before paying rent or salaries.",
    },
    "Net Profit": {
        "meaning": "The actual money left over after paying all business costs, salaries, interest, and taxes (the 'bottom line').",
        "example": "If revenue is ₹10,000 and total expenses + taxes are ₹8,500, net profit is ₹1,500.",
    },
    "Profit Margin": {
        "meaning": "The percentage of revenue that turns into net profit (Net Profit ÷ Revenue). Higher margins show better cost efficiency.",
        "example": "A 15% profit margin means the company keeps ₹15 as profit from every ₹100 of sales.",
    },
    "Volatility": {
        "meaning": "How sharply a stock's price swings up and down. High volatility means wider, less predictable price moves.",
        "example": "A low-volatility stock might move ±0.8% a day, whereas a high-volatility stock can swing ±3% or more.",
    },
    "Historical Return": {
        "meaning": "The percentage gain or loss a stock delivered over a past period (for example, 1 year or 5 years).",
        "example": "A +20% 1-year return means ₹10,000 invested 1 year ago grew to ₹12,000 (excluding dividends/fees).",
    },
    "Forecasted Price": {
        "meaning": "An AI model estimate of where the stock price might trade after a chosen number of business days, based strictly on historical patterns—not a guarantee.",
        "example": "If today's close is ₹1,250 and the 10-day forecast is ₹1,275, the model estimates a +2.0% move.",
    },
    "MAE": {
        "meaning": "Mean Absolute Error — the average rupee difference between past model predictions and actual prices on the test dataset.",
        "example": "An MAE of ₹18 on a ₹1,250 stock means predictions were off by ₹18 on average (~1.4%).",
    },
    "RMSE": {
        "meaning": "Root Mean Squared Error — similar to MAE, but penalizes large prediction misses more heavily so big errors stand out.",
        "example": "If one day's error is ₹60 instead of ₹15, RMSE rises noticeably faster than MAE.",
    },
    "R² Score": {
        "meaning": "Indicates how well the model explains price variation in the historical test data (1.0 is perfect; closer to 1.0 means tighter historical fit).",
        "example": "An R² of 0.85 means the model captured 85% of price movement variation on the untouched test period.",
    },
}

PAGE_GUIDES: dict[str, dict[str, str]] = {
    "home": {
        "title": "Dashboard (Home)",
        "purpose": "Your starting hub showing market snapshots for Reliance, TCS, Infosys, and Bajaj Finance, plus quick links to every tool.",
    },
    "select": {
        "title": "Explore Stocks",
        "purpose": "Browse supported companies, save favorites to My Watchlist, and compare companies side by side.",
    },
    "portfolio": {
        "title": "My Portfolio",
        "purpose": "Enter simulated or manual holdings to track total invested money, current value, profit/loss, diversification, and risk.",
    },
    "overview": {
        "title": "Stock Analysis",
        "purpose": "See historical price charts, volatility risk, company financials, Random Forest + LSTM forecasts, and model backtest accuracy.",
    },
    "forecast": {
        "title": "AI Insights",
        "purpose": "Chat with StockScope's Gemini AI educator, read plain-English financial guides, compare companies, and review AI summaries.",
    },
    "recommend": {
        "title": "Recommendations",
        "purpose": "View BUY / HOLD / SELL decision-support signals with transparent evidence, risk factors, and downloadable PDF reports.",
    },
    "profile": {
        "title": "Profile",
        "purpose": "Manage your Beginner / Advanced viewing mode, investment budget, risk preference, and account settings.",
    },
}

_RF_FEATURE_LABELS: dict[str, tuple[str, str]] = {
    "ret_1": ("1-Day Price Return", "How much the stock moved on the latest trading day."),
    "ret_5": ("5-Day Price Return", "Short-term momentum over the past week of trading."),
    "ret_10": ("10-Day Price Return", "Two-week price trend direction and strength."),
    "ma5_gap": ("5-Day Trend Gap", "How far the current price sits above or below its 5-day average."),
    "ma10_gap": ("10-Day Trend Gap", "Distance between current price and its 10-day average."),
    "ma20_gap": ("20-Day Trend Gap", "Distance between current price and its ~1-month average."),
    "ma50_gap": ("50-Day Trend Gap", "Distance between current price and its ~10-week trend line."),
    "vol_20": ("20-Day Volatility", "How bumpy or calm daily price swings have been over the past month."),
    "rsi_14": ("14-Day RSI Momentum", "Measures whether recent buying or selling pressure looks stretched."),
    "macd_gap": ("MACD Trend Spread", "Compares short-term vs. medium-term moving averages for trend shifts."),
    "range_pct": ("Daily High-Low Range", "How wide the price swung between the day's highest and lowest points."),
    "lag1_ret": ("Yesterday's Return", "Price change from 1 session ago."),
    "lag2_ret": ("2 Days Ago Return", "Price change from 2 sessions ago."),
    "lag3_ret": ("3 Days Ago Return", "Price change from 3 sessions ago."),
}


def get_real_rf_feature_importances(symbol: str, top_n: int = 5) -> list[dict[str, Any]]:
    """Load real feature_importances_ from the company's trained Random Forest .pkl if available."""
    prefix = symbol.replace(".", "_").upper()
    candidates = [
        HYBRID_MODELS_DIR / prefix / "rf_model.pkl",
        HYBRID_MODELS_DIR / f"{symbol.split('.')[0].lower()}_rf.pkl",
        HYBRID_MODELS_DIR / f"{prefix.lower()}_rf.pkl",
    ]
    rf_path: Path | None = next((p for p in candidates if p.exists()), None)
    if rf_path is None:
        return []
    try:
        model = joblib.load(rf_path)
        importances = getattr(model, "feature_importances_", None)
        if importances is None or len(importances) != len(RF_FEATURE_NAMES):
            return []
        pairs = sorted(
            zip(RF_FEATURE_NAMES, [float(x) for x in importances]),
            key=lambda item: item[1],
            reverse=True,
        )[:top_n]
        out: list[dict[str, Any]] = []
        for feat, imp in pairs:
            friendly, desc = _RF_FEATURE_LABELS.get(feat, (feat, "Historical technical indicator."))
            out.append(
                {
                    "feature": feat,
                    "label": friendly,
                    "importance_pct": round(imp * 100.0, 1),
                    "description": desc,
                }
            )
        return out
    except Exception:
        return []


def explain_recommendation_evidence(
    bundle: dict[str, Any],
    fundamentals: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build grounded 'Why are we suggesting this?' & 'What to consider' lists from real outputs."""
    quote = bundle["quote"]
    rec = bundle["recommendation"]
    risk = bundle["risk"]
    hybrid = bundle["hybrid"]
    currency = quote.currency

    why_points: list[str] = []
    if hybrid.available:
        hyb_pct = ((hybrid.hybrid_horizon_final / quote.latest_close) - 1.0) * 100.0 if quote.latest_close else 0.0
        why_points.append(
            f"**Model Forecast ({hybrid.horizon_days}D):** The Hybrid ensemble estimates {currency}{hybrid.hybrid_horizon_final:,.2f} "
            f"({hyb_pct:+.2f}% vs. {currency}{quote.latest_close:,.2f}), blending Random Forest ({hybrid.rf_weight*100:.0f}%) "
            f"and LSTM ({hybrid.lstm_weight*100:.0f}%)."
        )

    feats = bundle.get("features")
    if feats is not None and not feats.empty:
        last_row = feats.iloc[-1]
        rsi_val = float(last_row.get("RSI_14", 0.0)) if "RSI_14" in feats.columns else None
        sma20 = float(last_row.get("SMA_20", 0.0)) if "SMA_20" in feats.columns else None
        if rsi_val is not None and sma20:
            pos_vs_sma = "above" if quote.latest_close >= sma20 else "below"
            why_points.append(
                f"**Historical Price Signals:** Price is trading {pos_vs_sma} its 20-day average ({currency}{sma20:,.2f}), "
                f"with 14-day RSI at {rsi_val:.1f}."
            )

    if fundamentals:
        trend = fundamentals.get("performance_trend", "N/A")
        nm = fundamentals.get("net_profit_margin")
        nm_str = f"{nm*100:.1f}%" if isinstance(nm, (int, float)) else "N/A"
        why_points.append(
            f"**Company Fundamentals ({fundamentals.get('annual_period_end', 'Latest FY')}):** "
            f"Financial trend is **{trend}** with a net profit margin of **{nm_str}**."
        )
    else:
        why_points.append(
            "**Company Fundamentals:** Live fundamental ratios are currently unavailable or not cached for this session."
        )

    why_points.append(
        f"**Risk Profile:** Realized volatility places this stock in the **{risk.get('risk_level', 'Moderate')}** risk band "
        f"(annualized volatility {risk.get('annualized_volatility_pct', 0.0):.1f}%)."
    )

    consider_points = [
        "**Models only see past prices:** Random Forest and LSTM cannot foresee breaking news, earnings surprises, RBI rate decisions, or global shocks.",
        "**Forecast errors happen:** Recursive multi-day predictions accumulate uncertainty the further ahead they project.",
        "**Your own situation matters:** Consider your investment time horizon, cash needs, and diversification—never put all capital into one stock.",
        "**Educational decision support only:** This signal is generated by research models and is not personalized financial advice or a guarantee of profit.",
    ]

    return {
        "why_points": why_points,
        "consider_points": consider_points,
    }
