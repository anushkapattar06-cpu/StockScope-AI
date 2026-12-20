"""Tests for Watchlist, User Isolation, Comparison, Model Performance, PDF Reports, and Public AI Demo."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from services.auth import authenticate_user, register_user
from services.database import (
    add_to_user_watchlist,
    get_user_preferences,
    get_user_report_history,
    get_user_watchlist,
    init_database,
    load_historical_prices,
    remove_from_user_watchlist,
    save_report_history,
    save_user_preferences,
)
from services.hybrid_forecasting import run_company_hybrid_forecast
from services.pdf_reports import generate_stock_analysis_pdf
from ui.steps import load_company_bundle

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


class PerUserPersistenceIsolationTests(unittest.TestCase):
    def test_watchlist_preferences_and_reports_isolated_per_user(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "iso.db"
            init_database(db)
            u1 = register_user("user_one", "Password#111", email="u1@example.com", db_path=db)
            u2 = register_user("user_two", "Password#222", email="u2@example.com", db_path=db)

            # User 1 adds watchlist, preferences, and report history
            add_to_user_watchlist(int(u1["id"]), "RELIANCE.NS", db)
            add_to_user_watchlist(int(u1["id"]), "TCS.NS", db)
            save_user_preferences(
                int(u1["id"]),
                display_name="User One",
                investment_budget=150000.0,
                risk_preference="Conservative",
                db_path=db,
            )
            save_report_history(int(u1["id"]), "RELIANCE.NS", "2026-12-18", 1269.67, "HOLD", db)

            # User 2 adds only INFY.NS
            add_to_user_watchlist(int(u2["id"]), "INFY.NS", db)

            # Verify strict isolation
            wl1 = [w["symbol"] for w in get_user_watchlist(int(u1["id"]), db)]
            wl2 = [w["symbol"] for w in get_user_watchlist(int(u2["id"]), db)]
            self.assertEqual(set(wl1), {"RELIANCE.NS", "TCS.NS"})
            self.assertEqual(wl2, ["INFY.NS"])

            self.assertEqual(get_user_preferences(int(u1["id"]), db)["risk_preference"], "Conservative")
            self.assertEqual(get_user_preferences(int(u2["id"]), db)["risk_preference"], "Moderate")

            self.assertEqual(len(get_user_report_history(int(u1["id"]), db_path=db)), 1)
            self.assertEqual(len(get_user_report_history(int(u2["id"]), db_path=db)), 0)

            # Simulate logout & re-login: watchlist persists
            u1_re = authenticate_user("u1@example.com", "Password#111", db_path=db)
            self.assertIsNotNone(u1_re)
            self.assertEqual(set(w["symbol"] for w in get_user_watchlist(int(u1_re["id"]), db)), {"RELIANCE.NS", "TCS.NS"})

            remove_from_user_watchlist(int(u1["id"]), "TCS.NS", db)
            self.assertEqual([w["symbol"] for w in get_user_watchlist(int(u1["id"]), db)], ["RELIANCE.NS"])


class PdfReportAndModelsTests(unittest.TestCase):
    def test_pdf_report_generation_uses_real_bundle(self) -> None:
        df = load_historical_prices("RELIANCE.NS")
        self.assertFalse(df.empty)
        with patch("ui.steps.load_cached_market_data", return_value=df):
            bundle = load_company_bundle("RELIANCE.NS", horizon_days=10)
        pdf_bytes = generate_stock_analysis_pdf(bundle)
        self.assertTrue(pdf_bytes.startswith(b"%PDF-"))
        self.assertGreater(len(pdf_bytes), 10000)

    def test_all_four_companies_hybrid_forecasts_available(self) -> None:
        for sym in ("RELIANCE.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"):
            df = load_historical_prices(sym)
            out = run_company_hybrid_forecast(sym, df, horizon_days=10)
            self.assertTrue(out.available, f"{sym} hybrid failed: {out.reason}")
            self.assertGreater(out.hybrid_horizon_final, 0)


class PublicVsAuthenticatedFlowsTests(unittest.TestCase):
    def test_public_chatbot_demo_and_protected_pages(self) -> None:
        at = AppTest.from_file(APP_PATH, default_timeout=60)
        at.run()
        self.assertFalse(at.exception)

        # Public visitor opens floating AI Assistant via the hero button and asks a general sample question
        at.button(key="pub_ai_assistant_btn").click().run()
        self.assertTrue(at.session_state["chat_open"])
        with patch("services.gemini_assistant.resolve_gemini_api_key", return_value=None):
            at.button(key="chat_quick_Rev vs Profit").click().run()
        self.assertFalse(at.exception)
        self.assertEqual(at.session_state["public_chat_count"], 1)
        self.assertTrue(
            any("Revenue" in m["content"] for m in at.session_state["public_chat_messages"])
        )

        # Restricted prompt in floating public chatbot triggers sign-in prompt
        at.text_input(key="floating_chat_input").input("Analyze my portfolio").run()
        # Verify protected page gate:
        for page_key in ("select", "portfolio", "overview", "forecast", "recommend", "profile"):
            at.session_state["active_step"] = page_key
            at.run()
            self.assertEqual(at.session_state["active_step"], "auth")
            self.assertEqual(at.session_state["post_login_redirect"], page_key)

        # Authenticated regular user can open all 7 main navigation pages
        at.session_state["current_user"] = {
            "id": 1,
            "username": "demo_tester",
            "email": "demo@example.com",
            "role": "user",
            "is_active": True,
        }
        for page_key in ("home", "select", "portfolio", "overview", "forecast", "recommend", "profile"):
            at.session_state["active_step"] = page_key
            at.run()
            self.assertFalse(at.exception, f"Error on {page_key}: {at.exception}")
            self.assertEqual(at.session_state["active_step"], page_key)

        # Legacy route aliases resolve cleanly into Explore Stocks / Stock Analysis
        for legacy_key, expected_key in (("watchlist", "select"), ("compare", "select"), ("models", "overview")):
            at.session_state["active_step"] = legacy_key
            at.run()
            self.assertFalse(at.exception, f"Error on {legacy_key}: {at.exception}")
            self.assertEqual(at.session_state["active_step"], expected_key)

        # Logout revokes access to protected pages
        at.button(key="hdr_logout_btn").click().run()
        self.assertIsNone(at.session_state["current_user"])
        at.session_state["active_step"] = "forecast"
        at.run()
        self.assertEqual(at.session_state["active_step"], "auth")


if __name__ == "__main__":
    unittest.main()
