"""Portfolio evaluation, allocation breakdown, and educational insights."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import pandas as pd

from risk_prediction import analyze_risk
from services.companies import currency_for_symbol, get_company_profile

RISK_PREFERENCES: tuple[str, ...] = ("Conservative", "Moderate", "Aggressive")

_RISK_COMPATIBILITY: dict[str, set[str]] = {
    "Conservative": {"Lower"},
    "Moderate": {"Lower", "Moderate"},
    "Aggressive": {"Lower", "Moderate", "Higher"},
}


@dataclass(frozen=True)
class PortfolioHoldingInput:
    """User-entered holding position."""

    symbol: str
    shares: float
    purchase_price: float
    company_name: str = ""


@dataclass(frozen=True)
class EvaluatedHolding:
    """Computed valuation, P&L, allocation, and volatility profile for a holding."""

    symbol: str
    company_name: str
    currency: str
    shares: float
    purchase_price: float
    current_price: float
    invested_amount: float
    current_value: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    allocation_pct: float
    risk_level: str
    annualized_volatility: float | None
    maximum_drawdown: float | None
    risk_aligned: bool | None


@dataclass(frozen=True)
class PortfolioEvaluation:
    """Portfolio-level summary metrics and educational observations."""

    budget: float
    risk_preference: str
    total_invested: float
    total_value: float
    remaining_budget: float
    unrealized_pnl: float
    unrealized_pnl_pct: float
    holdings: tuple[EvaluatedHolding, ...]
    recommendations: tuple[str, ...]
    warnings: tuple[str, ...]


def evaluate_portfolio(
    budget: float,
    risk_preference: str,
    holdings: list[PortfolioHoldingInput],
    price_history_by_symbol: Mapping[str, pd.DataFrame],
) -> PortfolioEvaluation:
    """Evaluate portfolio value, P&L, allocations, and validated educational insights."""
    if budget < 0:
        raise ValueError("Investment budget cannot be negative.")
    if risk_preference not in RISK_PREFERENCES:
        raise ValueError(f"Risk preference must be one of {RISK_PREFERENCES}.")

    allowed_risk_bands = _RISK_COMPATIBILITY[risk_preference]
    preliminary: list[dict[str, object]] = []
    warnings: list[str] = []

    for item in holdings:
        if item.shares <= 0 or item.purchase_price <= 0:
            raise ValueError(
                f"Shares and purchase price must be positive for {item.symbol}."
            )
        profile = get_company_profile(item.symbol)
        symbol = profile.symbol
        company_name = item.company_name.strip() or profile.name
        history = price_history_by_symbol.get(symbol)

        invested = float(item.shares * item.purchase_price)
        if history is not None and not history.empty and "Close" in history.columns:
            closes = pd.to_numeric(history["Close"], errors="coerce").dropna()
            current_price = float(closes.iloc[-1]) if not closes.empty else float(item.purchase_price)
            try:
                risk_metrics = analyze_risk(closes)
                risk_level = str(risk_metrics["risk_level"])
                ann_vol = float(risk_metrics["recent_annualized_volatility"])
                max_dd = float(risk_metrics["maximum_drawdown"])
                risk_aligned = risk_level in allowed_risk_bands
            except ValueError:
                risk_level = "Unavailable"
                ann_vol = None
                max_dd = None
                risk_aligned = None
        else:
            current_price = float(item.purchase_price)
            risk_level = "Unavailable"
            ann_vol = None
            max_dd = None
            risk_aligned = None
            warnings.append(
                f"Live historical pricing unavailable for {symbol}; valued at cost basis."
            )

        current_value = float(item.shares * current_price)
        pnl = current_value - invested
        pnl_pct = (pnl / invested * 100.0) if invested > 0 else 0.0
        preliminary.append(
            {
                "symbol": symbol,
                "company_name": company_name,
                "currency": currency_for_symbol(symbol),
                "shares": float(item.shares),
                "purchase_price": float(item.purchase_price),
                "current_price": current_price,
                "invested_amount": invested,
                "current_value": current_value,
                "unrealized_pnl": pnl,
                "unrealized_pnl_pct": pnl_pct,
                "risk_level": risk_level,
                "annualized_volatility": ann_vol,
                "maximum_drawdown": max_dd,
                "risk_aligned": risk_aligned,
            }
        )

    total_invested = sum(float(row["invested_amount"]) for row in preliminary)
    total_value = sum(float(row["current_value"]) for row in preliminary)
    remaining_budget = float(budget) - total_invested
    total_pnl = total_value - total_invested
    total_pnl_pct = (total_pnl / total_invested * 100.0) if total_invested > 0 else 0.0

    evaluated_holdings = tuple(
        EvaluatedHolding(
            symbol=str(row["symbol"]),
            company_name=str(row["company_name"]),
            currency=str(row["currency"]),
            shares=float(row["shares"]),
            purchase_price=float(row["purchase_price"]),
            current_price=float(row["current_price"]),
            invested_amount=float(row["invested_amount"]),
            current_value=float(row["current_value"]),
            unrealized_pnl=float(row["unrealized_pnl"]),
            unrealized_pnl_pct=float(row["unrealized_pnl_pct"]),
            allocation_pct=(
                (float(row["current_value"]) / total_value * 100.0)
                if total_value > 0
                else 0.0
            ),
            risk_level=str(row["risk_level"]),
            annualized_volatility=row["annualized_volatility"],  # type: ignore[arg-type]
            maximum_drawdown=row["maximum_drawdown"],  # type: ignore[arg-type]
            risk_aligned=row["risk_aligned"],  # type: ignore[arg-type]
        )
        for row in preliminary
    )

    recommendations = _build_educational_recommendations(
        budget=budget,
        remaining_budget=remaining_budget,
        risk_preference=risk_preference,
        holdings=evaluated_holdings,
    )
    return PortfolioEvaluation(
        budget=float(budget),
        risk_preference=risk_preference,
        total_invested=total_invested,
        total_value=total_value,
        remaining_budget=remaining_budget,
        unrealized_pnl=total_pnl,
        unrealized_pnl_pct=total_pnl_pct,
        holdings=evaluated_holdings,
        recommendations=tuple(recommendations),
        warnings=tuple(warnings),
    )


def _build_educational_recommendations(
    budget: float,
    remaining_budget: float,
    risk_preference: str,
    holdings: tuple[EvaluatedHolding, ...],
) -> list[str]:
    notes: list[str] = []
    if not holdings:
        notes.append(
            "Add one or more positions above to review realized volatility alignment, "
            "position sizing, and drawdown exposure against your budget."
        )
        return notes

    currencies = {h.currency for h in holdings}
    if len(currencies) > 1:
        notes.append(
            "Holdings span multiple currencies; totals reflect nominal sums without FX conversion."
        )

    if budget > 0 and remaining_budget < 0:
        notes.append(
            f"Allocated cost exceeds the stated budget by {abs(remaining_budget):,.2f}. "
            "Consider sizing positions or raising the planned capital ceiling."
        )
    elif budget > 0 and remaining_budget > budget * 0.25:
        notes.append(
            f"{remaining_budget / budget:.1%} of your stated budget remains unallocated, "
            "providing a liquidity buffer for staggered entries or diversification."
        )

    if len(holdings) == 1:
        notes.append(
            f"100% of invested capital is concentrated in {holdings[0].symbol}. "
            "Single-stock concentration amplifies idiosyncratic volatility."
        )
    else:
        top_holding = max(holdings, key=lambda h: h.allocation_pct)
        if top_holding.allocation_pct >= 50.0:
            notes.append(
                f"{top_holding.symbol} accounts for {top_holding.allocation_pct:.1f}% of "
                "portfolio value; reviewing position weights can reduce single-name risk."
            )

    misaligned = [h for h in holdings if h.risk_aligned is False]
    if misaligned:
        names = ", ".join(
            f"{h.symbol} ({h.risk_level} risk, "
            f"{(h.annualized_volatility or 0.0):.1%} trailing vol)"
            for h in misaligned
        )
        notes.append(
            f"Risk mismatch for a {risk_preference} profile: {names}. "
            "Trailing 20-session realized volatility exceeds your selected band."
        )
    elif all(h.risk_aligned is True for h in holdings):
        notes.append(
            f"All evaluated positions fall within trailing volatility bands consistent "
            f"with a {risk_preference} preference."
        )

    notes.append(
        "Educational note: observations are derived strictly from historical realized "
        "volatility, observed drawdowns, and cost basis—never guaranteed returns."
    )
    return notes
