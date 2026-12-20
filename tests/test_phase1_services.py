import unittest

import numpy as np
import pandas as pd

from feature_extraction import add_technical_indicators
from risk_prediction import analyze_risk
from services.analysis_pipeline import (
    build_decision_support,
    compute_quote_snapshot,
    slice_timeframe,
)
from services.companies import (
    FEATURED_COMPANIES,
    resolve_company_query,
    search_suggestions,
)
from services.gemini_assistant import ask_stockscope_assistant
from services.model_compatibility import evaluate_pretrained_models, load_pretrained_bundle
from services.portfolio_engine import PortfolioHoldingInput, evaluate_portfolio


def _make_ohlcv(start_price: float, sessions: int = 120, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2025-01-01", periods=sessions, freq="B")
    returns = rng.normal(0.0005, 0.012, size=sessions)
    close = start_price * np.cumprod(1 + returns)
    open_p = close * (1 + rng.normal(0.0, 0.004, size=sessions))
    high = np.maximum(open_p, close) * (1 + np.abs(rng.normal(0.004, 0.003, size=sessions)))
    low = np.minimum(open_p, close) * (1 - np.abs(rng.normal(0.004, 0.003, size=sessions)))
    volume = rng.integers(1_000_000, 12_000_000, size=sessions).astype(float)
    return pd.DataFrame(
        {
            "Open": open_p,
            "High": high,
            "Low": low,
            "Close": close,
            "Volume": volume,
        },
        index=dates,
    )


class Phase1ServicesTests(unittest.TestCase):
    def test_featured_companies_and_search_resolution(self) -> None:
        symbols = [c.symbol for c in FEATURED_COMPANIES]
        self.assertEqual(
            symbols,
            ["RELIANCE.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"],
        )
        sym, profile = resolve_company_query("bajaj finance")
        self.assertEqual(sym, "BAJFINANCE.NS")
        self.assertEqual(profile.currency, "₹")

        suggestions = search_suggestions("infy")
        self.assertTrue(any(item.symbol == "INFY.NS" for item in suggestions))

    def test_pretrained_bundle_loads_all_four_artifacts(self) -> None:
        bundle = load_pretrained_bundle()
        self.assertIsNotNone(bundle.lstm_model)
        self.assertIsNotNone(bundle.lstm_scaler)
        self.assertIsNotNone(bundle.rf_package)
        self.assertIsNotNone(bundle.direction_package)
        self.assertEqual(bundle.load_errors, {})

    def test_pretrained_gate_validates_reliance_and_blocks_other_tickers(self) -> None:
        reliance_data = _make_ohlcv(1250.0, sessions=120)
        rel_result = evaluate_pretrained_models("RELIANCE.NS", reliance_data)
        self.assertTrue(rel_result.is_ticker_compatible)
        self.assertTrue(rel_result.lstm_next_day.available)
        self.assertTrue(rel_result.rf_next_day.available)
        self.assertTrue(rel_result.direction_next_day.available)
        self.assertIn(rel_result.direction_next_day.predicted_direction, {"UP", "DOWN"})

        # Even if Infosys shares a similar numeric price scale, gate must reject it.
        infy_data = _make_ohlcv(1350.0, sessions=120)
        infy_result = evaluate_pretrained_models("INFY.NS", infy_data)
        self.assertFalse(infy_result.is_ticker_compatible)
        self.assertFalse(infy_result.lstm_next_day.available)
        self.assertFalse(infy_result.rf_next_day.available)
        self.assertFalse(infy_result.direction_next_day.available)
        self.assertIsNone(infy_result.lstm_next_day.predicted_price)
        self.assertIsNone(infy_result.rf_next_day.predicted_price)
        self.assertEqual(infy_result.rf_next_day.status, "unavailable_ticker")

        # Out-of-domain Reliance price must not extrapolate RF/LSTM falsely.
        out_of_domain_rel = _make_ohlcv(4200.0, sessions=120)
        ood_result = evaluate_pretrained_models("RELIANCE.NS", out_of_domain_rel)
        self.assertFalse(ood_result.rf_next_day.available)
        self.assertEqual(ood_result.rf_next_day.status, "unavailable_domain")

    def test_timeframe_slicing_and_decision_support(self) -> None:
        ohlcv = _make_ohlcv(1280.0, sessions=400)
        self.assertLess(len(slice_timeframe(ohlcv, "1M")), len(slice_timeframe(ohlcv, "1Y")))
        self.assertEqual(len(slice_timeframe(ohlcv, "ALL")), 400)
        self.assertGreaterEqual(len(slice_timeframe(ohlcv, "1W")), 5)

        features = add_technical_indicators(ohlcv)
        stat_risk = analyze_risk(ohlcv["Close"])
        rel_quote = compute_quote_snapshot("RELIANCE.NS", ohlcv)
        rel_pretrained = evaluate_pretrained_models("RELIANCE.NS", ohlcv)
        rel_decision = build_decision_support(rel_quote, features, stat_risk, rel_pretrained)
        self.assertTrue(rel_decision.signal_available)
        self.assertIn(rel_decision.recommendation, {"BUY", "SELL", "HOLD"})

        tcs_quote = compute_quote_snapshot("TCS.NS", ohlcv)
        tcs_pretrained = evaluate_pretrained_models("TCS.NS", ohlcv)
        tcs_decision = build_decision_support(tcs_quote, features, stat_risk, tcs_pretrained)
        self.assertFalse(tcs_decision.signal_available)
        self.assertIsNone(tcs_decision.recommendation)

    def test_portfolio_evaluation_and_assistant_fallback(self) -> None:
        rel_hist = _make_ohlcv(1300.0, sessions=90)
        tcs_hist = _make_ohlcv(3800.0, sessions=90)
        summary = evaluate_portfolio(
            budget=200000.0,
            risk_preference="Conservative",
            holdings=[
                PortfolioHoldingInput("RELIANCE.NS", shares=20, purchase_price=1200.0),
                PortfolioHoldingInput("TCS.NS", shares=10, purchase_price=3700.0),
            ],
            price_history_by_symbol={"RELIANCE.NS": rel_hist, "TCS.NS": tcs_hist},
        )
        self.assertAlmostEqual(summary.total_invested, 61000.0)
        self.assertAlmostEqual(summary.remaining_budget, 139000.0)
        self.assertEqual(len(summary.holdings), 2)
        self.assertAlmostEqual(sum(h.allocation_pct for h in summary.holdings), 100.0, places=4)

        reply = ask_stockscope_assistant(
            "Explain RSI and why TCS pretrained models are unavailable",
            history=[],
            context={
                "active_stock": {"symbol": "TCS.NS", "name": "Tata Consultancy Services", "currency": "₹", "latest_close": 3850.0, "day_change_pct": 1.2},
                "indicators": {"rsi_14": None, "macd": 12.3, "macd_signal": 10.1},
                "pretrained_models": {"is_ticker_compatible": False},
            },
        )
        self.assertEqual(reply.mode, "local_fallback")
        self.assertIn("RELIANCE.NS", reply.text)


if __name__ == "__main__":
    unittest.main()
