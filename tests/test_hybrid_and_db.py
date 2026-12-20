"""Unit and integration tests for SQLite persistence, hybrid ensemble, Gemini AI, and 8-step UI."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

from services.database import (
    clear_chat_history,
    delete_portfolio_holding,
    get_recent_analyses,
    init_database,
    list_companies,
    load_chat_history,
    load_historical_prices,
    load_portfolio_state,
    save_chat_message,
    save_forecast_and_recommendation,
    save_historical_prices,
    save_portfolio_settings,
    upsert_portfolio_holding,
)
from services.gemini_assistant import ask_stockscope_assistant
from services.hybrid_forecasting import (
    _compute_validation_weights,
    company_model_dir,
    has_trained_hybrid_models,
    run_company_hybrid_forecast,
)
from ui import charts


class DatabaseTests(unittest.TestCase):
    def test_sqlite_full_lifecycle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "test_stockscope.db"
            init_database(db)

            companies = list_companies(db)
            symbols = {c["symbol"] for c in companies}
            self.assertEqual(
                symbols,
                {"RELIANCE.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"},
            )

            # Historical prices save & load
            idx = pd.date_range("2025-01-01", periods=5, freq="B")
            df = pd.DataFrame(
                {
                    "Open": [1200, 1210, 1220, 1215, 1230],
                    "High": [1215, 1225, 1230, 1225, 1245],
                    "Low": [1195, 1205, 1210, 1208, 1222],
                    "Close": [1210, 1218, 1216, 1224, 1240],
                    "Volume": [1e6, 1.2e6, 0.9e6, 1.1e6, 1.4e6],
                },
                index=idx,
            )
            self.assertEqual(save_historical_prices("RELIANCE.NS", df, db), 5)
            loaded = load_historical_prices("RELIANCE.NS", db)
            self.assertEqual(len(loaded), 5)
            self.assertAlmostEqual(float(loaded["Close"].iloc[-1]), 1240.0)

            # Portfolio CRUD
            save_portfolio_settings(500000.0, "Aggressive", db)
            upsert_portfolio_holding("TCS.NS", "Tata Consultancy Services", 10, 3500.0, db)
            budget, risk_pref, holdings = load_portfolio_state(db)
            self.assertAlmostEqual(budget, 500000.0)
            self.assertEqual(risk_pref, "Aggressive")
            self.assertEqual(len(holdings), 1)
            delete_portfolio_holding("TCS.NS", db)
            _, _, holdings_after = load_portfolio_state(db)
            self.assertEqual(holdings_after, [])

            # Forecast + recommendation persistence & dedupe
            run_id_1 = save_forecast_and_recommendation(
                symbol="INFY.NS",
                as_of_date="2025-01-07",
                horizon_days=10,
                latest_close=1500.0,
                rf_pred=1510.0,
                lstm_pred=1520.0,
                hybrid_pred=1516.0,
                rf_weight=0.4,
                lstm_weight=0.6,
                rf_metrics={"mae": 18.0, "rmse": 24.0, "r2": 0.72},
                lstm_metrics={"mae": 15.0, "rmse": 20.0, "r2": 0.78},
                hybrid_metrics={"mae": 14.0, "rmse": 19.0, "r2": 0.80},
                forecast_series={"dates": ["2025-01-08"], "rf": [1510.0], "lstm": [1520.0], "hybrid": [1516.0]},
                recommendation="BUY",
                expected_change_pct=1.07,
                risk_level="Moderate",
                annualized_volatility=0.25,
                max_drawdown=-0.18,
                explanation="Modest upside with moderate volatility.",
                reasons=["Hybrid projects +1.07%."],
                db_path=db,
            )
            run_id_2 = save_forecast_and_recommendation(
                symbol="INFY.NS",
                as_of_date="2025-01-07",
                horizon_days=10,
                latest_close=1500.0,
                rf_pred=1510.0,
                lstm_pred=1520.0,
                hybrid_pred=1516.0,
                rf_weight=0.4,
                lstm_weight=0.6,
                rf_metrics={"mae": 18.0, "rmse": 24.0, "r2": 0.72},
                lstm_metrics={"mae": 15.0, "rmse": 20.0, "r2": 0.78},
                hybrid_metrics={"mae": 14.0, "rmse": 19.0, "r2": 0.80},
                forecast_series={"dates": ["2025-01-08"], "rf": [1510.0], "lstm": [1520.0], "hybrid": [1516.0]},
                recommendation="BUY",
                expected_change_pct=1.07,
                risk_level="Moderate",
                annualized_volatility=0.25,
                max_drawdown=-0.18,
                explanation="Modest upside with moderate volatility.",
                reasons=["Hybrid projects +1.07%."],
                db_path=db,
            )
            self.assertEqual(run_id_1, run_id_2)
            recent = get_recent_analyses(limit=5, db_path=db)
            self.assertEqual(len(recent), 1)
            self.assertEqual(recent[0]["recommendation"], "BUY")

            # Chat history
            save_chat_message("sess1", "user", "What is MAE?", active_symbol="INFY.NS", active_page="4 · Forecast", db_path=db)
            save_chat_message("sess1", "assistant", "Average error.", mode="local_fallback", db_path=db)
            self.assertEqual(len(load_chat_history("sess1", db_path=db)), 2)
            clear_chat_history("sess1", db_path=db)
            self.assertEqual(load_chat_history("sess1", db_path=db), [])


class HybridEnsembleTests(unittest.TestCase):
    def test_validation_inverse_rmse_weights(self) -> None:
        w_rf, w_lstm = _compute_validation_weights(rf_rmse_val=10.0, lstm_rmse_val=30.0)
        self.assertAlmostEqual(w_rf + w_lstm, 1.0)
        self.assertGreater(w_rf, w_lstm)
        self.assertAlmostEqual(w_rf, 0.75)

    def test_isolated_company_dirs_and_missing_model_guard(self) -> None:
        self.assertNotEqual(company_model_dir("RELIANCE.NS"), company_model_dir("TCS.NS"))
        self.assertFalse(has_trained_hybrid_models("UNKNOWNCO.NS"))
        out = run_company_hybrid_forecast("UNKNOWNCO.NS", pd.DataFrame())
        self.assertFalse(out.available)
        self.assertIn("never substitute", out.reason)

    def test_hybrid_chart_builders(self) -> None:
        idx = pd.date_range("2025-01-01", periods=40, freq="B")
        df = pd.DataFrame({"Close": np.linspace(1200, 1280, 40)}, index=idx)
        fig1 = charts.build_hybrid_forecast_chart(
            df,
            ["2025-03-03", "2025-03-04"],
            [1282.0, 1285.0],
            [1284.0, 1290.0],
            [1283.0, 1287.5],
            "₹",
        )
        fig2 = charts.build_hybrid_holdout_chart(
            ["2025-02-25", "2025-02-26"],
            [1270.0, 1275.0],
            [1268.0, 1273.0],
            [1272.0, 1277.0],
            [1270.0, 1275.0],
            "₹",
        )
        fig3 = charts.build_ensemble_weights_chart(0.55, 0.45)
        self.assertIsNotNone(fig1.to_dict())
        self.assertIsNotNone(fig2.to_dict())
        self.assertIsNotNone(fig3.to_dict())


class GeminiBeginnerAssistantTests(unittest.TestCase):
    def setUp(self) -> None:
        self.ctx = {
            "active_page": "4 · Forecast",
            "active_stock": {"symbol": "TCS.NS", "name": "Tata Consultancy Services", "currency": "₹", "latest_close": 3800.0, "day_change_pct": 0.9, "as_of_date": "2026-12-18"},
            "indicators": {"rsi_14": 54.0, "macd": 3.2, "macd_signal": 2.1, "sma_20": 3760.0, "sma_50": 3710.0},
            "risk": {"risk_level": "Lower", "recent_annualized_volatility": 0.16, "maximum_drawdown": -0.14},
            "hybrid_forecast": {
                "available": True,
                "horizon_days": 10,
                "rf_horizon_final": 3840.0,
                "lstm_horizon_final": 3870.0,
                "hybrid_horizon_final": 3856.5,
                "rf_weight": 0.45,
                "lstm_weight": 0.55,
                "hybrid_metrics": {"mae": 22.0, "rmse": 29.5, "r2": 0.89},
            },
            "recommendation": {
                "recommendation": "BUY",
                "reference_price": 3800.0,
                "predicted_price": 3856.5,
                "expected_change_pct": 1.49,
                "risk_level": "Lower",
                "explanation": "Hybrid ensemble projects modest upside with lower volatility.",
            },
            "portfolio": {
                "holdings_count": 1,
                "risk_preference": "Moderate",
                "total_invested_fmt": "₹38,000.00",
                "total_value_fmt": "₹39,100.00",
                "unrealized_pnl_fmt": "+₹1,100.00",
                "unrealized_pnl_pct": 2.89,
                "remaining_budget_fmt": "₹212,000.00",
            },
        }

    def test_beginner_questions_local_fallback(self) -> None:
        with patch("services.gemini_assistant.resolve_gemini_api_key", return_value=None):
            r_hyb = ask_stockscope_assistant("How was the final hybrid prediction calculated?", [], self.ctx)
            self.assertEqual(r_hyb.mode, "local_fallback")
            self.assertIn("3,856.50", r_hyb.text)
            self.assertIn("45.0%", r_hyb.text)

            r_diff = ask_stockscope_assistant("What is the difference between LSTM and Random Forest?", [], self.ctx)
            self.assertIn("decision trees", r_diff.text)

            r_mae = ask_stockscope_assistant("What does MAE mean?", [], self.ctx)
            self.assertIn("Mean Absolute Error", r_mae.text)

            r_rec = ask_stockscope_assistant("Why did the AI recommend BUY?", [], self.ctx)
            self.assertIn("BUY", r_rec.text)

            r_port = ask_stockscope_assistant("How much have I invested in my portfolio?", [], self.ctx)
            self.assertIn("₹38,000.00", r_port.text)

    def test_gemini_api_mock_and_error_fallback(self) -> None:
        ok_resp = MagicMock(status_code=200)
        ok_resp.json.return_value = {"candidates": [{"content": {"parts": [{"text": "Grounded Gemini answer"}]}}]}
        with (
            patch("services.gemini_assistant.resolve_gemini_api_key", return_value="FAKE_KEY"),
            patch("services.gemini_assistant.requests.post", return_value=ok_resp) as m_post,
        ):
            res = ask_stockscope_assistant("Is this stock risky?", [], self.ctx)
            self.assertEqual(res.mode, "gemini")
            self.assertIn("3856.5", m_post.call_args[1]["json"]["system_instruction"]["parts"][0]["text"])

        err_resp = MagicMock(status_code=503)
        with (
            patch("services.gemini_assistant.resolve_gemini_api_key", return_value="FAKE_KEY"),
            patch("services.gemini_assistant.requests.post", return_value=err_resp),
        ):
            res2 = ask_stockscope_assistant("Is this stock risky?", [], self.ctx)
            self.assertEqual(res2.mode, "local_fallback")
            self.assertIn("Lower", res2.text)


if __name__ == "__main__":
    unittest.main()
