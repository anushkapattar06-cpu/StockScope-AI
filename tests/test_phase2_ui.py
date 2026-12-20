from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.testing.v1 import AppTest

from feature_extraction import add_technical_indicators
from model_training import ForecastResult
from services.portfolio_engine import EvaluatedHolding
from ui import charts

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


def _make_ohlcv(start_price: float, sessions: int = 580, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range("2024-01-01", periods=sessions, freq="B")
    regimes = np.repeat(
        np.array([0.006, 0.014, 0.025, 0.009]),
        int(np.ceil(sessions / 4)),
    )[:sessions]
    close = np.empty(sessions, dtype=float)
    close[0] = start_price
    for i in range(1, sessions):
        # Gentle mean reversion keeps synthetic series within realistic trading range.
        reversion = 0.03 * (start_price - close[i - 1]) / start_price
        shock = rng.normal(reversion, regimes[i])
        close[i] = max(10.0, close[i - 1] * (1.0 + shock))
    open_p = close * (1 + rng.normal(0.0, 0.003, size=sessions))
    high = np.maximum(open_p, close) * (1 + np.abs(rng.normal(0.004, 0.002, size=sessions)))
    low = np.minimum(open_p, close) * (1 - np.abs(rng.normal(0.004, 0.002, size=sessions)))
    volume = rng.integers(1_200_000, 15_000_000, size=sessions).astype(float)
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


class Phase2ChartsTests(unittest.TestCase):
    def test_all_plotly_chart_builders_return_figures(self) -> None:
        df = _make_ohlcv(1250.0, sessions=120)
        features = add_technical_indicators(df)
        future_dates = pd.bdate_range(df.index[-1] + pd.offsets.BDay(1), periods=10)
        forecast = ForecastResult(
            test_dates=df.index[-20:],
            actual=df["Close"].iloc[-20:].to_numpy(),
            predicted=df["Close"].iloc[-20:].to_numpy() * 1.005,
            future_dates=future_dates,
            future_prices=np.linspace(float(df["Close"].iloc[-1]), float(df["Close"].iloc[-1]) * 1.02, 10),
            train_size=100,
        )
        holdings = [
            EvaluatedHolding(
                symbol=f"STK{i}.NS",
                company_name=f"Stock {i}",
                currency="₹",
                shares=10.0,
                purchase_price=100.0,
                current_price=112.0,
                invested_amount=1000.0,
                current_value=1120.0,
                unrealized_pnl=120.0,
                unrealized_pnl_pct=12.0,
                allocation_pct=12.5,
                risk_level="Lower",
                annualized_volatility=0.14,
                maximum_drawdown=-0.06,
                risk_aligned=True,
            )
            for i in range(8)
        ]

        figures = [
            charts.build_price_volume_chart(features, "RELIANCE.NS", "₹", "Candlestick", True),
            charts.build_price_volume_chart(features, "RELIANCE.NS", "₹", "Area Line", False),
            charts.build_price_volume_chart(features.iloc[0:0], "RELIANCE.NS", "₹"),
            charts.build_technical_overlay_chart(features, "₹"),
            charts.build_rsi_chart(features),
            charts.build_macd_chart(features),
            charts.build_lstm_holdout_chart(forecast, "₹"),
            charts.build_lstm_projection_chart(df, forecast, "₹"),
            charts.build_drawdown_chart(df["Close"]),
            charts.build_return_histogram(features),
            charts.build_confusion_matrix_heatmap(np.eye(3, dtype=int) * 15, ("Lower", "Moderate", "Higher")),
            charts.build_feature_importance_chart([("Close_Lag_1", 0.45), ("RSI", 0.25)], "Top Drivers"),
            charts.build_portfolio_allocation_chart(holdings),
        ]
        for fig in figures:
            self.assertIsInstance(fig, go.Figure)


class Phase2AppUITests(unittest.TestCase):
    def setUp(self) -> None:
        st.cache_data.clear()

    def tearDown(self) -> None:
        st.cache_data.clear()

    def _login_test_user(self, at: AppTest) -> None:
        at.session_state["current_user"] = {
            "id": 101,
            "username": "tester",
            "email": "tester@example.com",
            "role": "user",
            "is_active": True,
        }

    def test_home_search_featured_companies_and_floating_chatbot(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=45)
        self._login_test_user(at)
        at.run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["active_step"], "home")

        # Navigate to Step 2 · Select Company
        at.button(key="home_start_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["active_step"], "select")

        button_keys = {b.key for b in at.button}
        for sym in ("RELIANCE.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"):
            self.assertIn(f"pick_{sym}", button_keys)

        # Live search filtering for Bajaj Finance
        at.text_input(key="step_company_search").input("bajaj").run()
        self.assertFalse(at.exception)
        self.assertIn("step_match_BAJFINANCE.NS", {b.key for b in at.button})

        # Open floating chatbot, run quick prompt, clear, and close
        at.button(key="stockscope_chat_toggle_btn").click().run()
        self.assertFalse(at.exception)
        self.assertTrue(at.session_state["chat_open"])

        at.button(key="chat_quick_Health?").click().run()
        self.assertFalse(at.exception)
        self.assertGreaterEqual(len(at.session_state["chatbot_messages"]), 3)

        at.button(key="chat_clear_btn").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(len(at.session_state["chatbot_messages"]), 1)

        at.button(key="chat_close_btn").click().run()
        self.assertFalse(at.exception)
        self.assertFalse(at.session_state["chat_open"])

    def test_terminal_flow_reliance_and_tcs_gating(self) -> None:
        rel_df = _make_ohlcv(1260.0, sessions=180, seed=7)
        tcs_df = _make_ohlcv(3850.0, sessions=180, seed=19)

        def fake_fetch(symbol: str, start, end) -> pd.DataFrame:
            return tcs_df if symbol == "TCS.NS" else rel_df

        with patch("services.analysis_pipeline.fetch_stock_data", side_effect=fake_fetch):
            at = AppTest.from_file(APP_PATH, default_timeout=90)
            self._login_test_user(at)
            at.run()

            at.button(key="step_nav_select").click().run()
            at.button(key="pick_RELIANCE.NS").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["active_step"], "overview")
            self.assertEqual(at.session_state["active_ticker"], "RELIANCE.NS")

            # Timeframe switch updates state cleanly
            at.button(key="ov_tf_3M").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["overview_tf"], "3M")

            # Visit AI Insights and Recommendations (Risk Insights sits inside Stock Analysis)
            for step_key in ("forecast", "recommend"):
                at.button(key=f"step_nav_{step_key}").click().run()
                self.assertFalse(at.exception)
                self.assertEqual(at.session_state["active_step"], step_key)

            # Switch to TCS.NS and confirm context switches cleanly
            at.button(key="step_nav_select").click().run()
            at.button(key="pick_TCS.NS").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["active_ticker"], "TCS.NS")
            self.assertEqual(at.session_state["terminal_context"]["active_stock"]["symbol"], "TCS.NS")

    def test_portfolio_workspace_add_evaluate_and_remove(self) -> None:
        rel_df = _make_ohlcv(1300.0, sessions=120, seed=3)

        with patch("services.analysis_pipeline.fetch_stock_data", return_value=rel_df):
            at = AppTest.from_file(APP_PATH, default_timeout=45)
            self._login_test_user(at)
            at.run()
            at.button(key="step_nav_portfolio").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(at.session_state["active_step"], "portfolio")

            at.button(key="portfolio_add_btn").click().run()
            self.assertFalse(at.exception)
            self.assertGreaterEqual(len(at.session_state["portfolio_holdings"]), 1)
            self.assertGreaterEqual(at.session_state["portfolio_context"]["holdings_count"], 1)

            at.button(key="portfolio_remove_btn").click().run()
            self.assertFalse(at.exception)
            self.assertEqual(len(at.session_state["portfolio_holdings"]), 0)


if __name__ == "__main__":
    unittest.main()
