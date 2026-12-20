"""Tests for Beginner Mode persistence and Explainable AI (XAI) helpers."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from services.auth import register_user
from services.database import get_user_preferences, init_database, save_user_preferences
from services.xai_explainer import (
    METRIC_GUIDE,
    PAGE_GUIDES,
    get_real_rf_feature_importances,
)


class XaiAndBeginnerModeTests(unittest.TestCase):
    def test_metric_and_page_guides_complete(self) -> None:
        required_metrics = {
            "Latest Close",
            "Previous Close",
            "Daily Change",
            "Trading Volume",
            "Market Capitalization",
            "P/E Ratio",
            "Revenue",
            "Net Profit",
            "Profit Margin",
            "Volatility",
            "Historical Return",
            "Forecasted Price",
            "MAE",
            "RMSE",
            "R² Score",
        }
        self.assertTrue(required_metrics.issubset(set(METRIC_GUIDE.keys())))
        for key in required_metrics:
            self.assertTrue(METRIC_GUIDE[key]["meaning"])
            self.assertTrue(METRIC_GUIDE[key]["example"])

        self.assertEqual(
            set(PAGE_GUIDES.keys()),
            {"home", "select", "portfolio", "overview", "forecast", "recommend", "profile"},
        )

    def test_real_rf_feature_importances_loaded(self) -> None:
        imps = get_real_rf_feature_importances("RELIANCE.NS", top_n=5)
        self.assertEqual(len(imps), 5)
        total = sum(x["importance_pct"] for x in imps)
        self.assertGreater(total, 0.0)
        self.assertLessEqual(total, 100.1)

    def test_experience_mode_persisted_per_user(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "xai_test.db"
            init_database(db)
            user = register_user("beg_tester", "StrongPass#2026", email="beg@example.com", db_path=db)
            uid = int(user["id"])

            defaults = get_user_preferences(uid, db)
            self.assertEqual(defaults["experience_mode"], "Beginner")

            save_user_preferences(
                uid,
                display_name="Beginner User",
                investment_budget=50000.0,
                risk_preference="Conservative",
                experience_mode="Advanced",
                db_path=db,
            )
            loaded = get_user_preferences(uid, db)
            self.assertEqual(loaded["experience_mode"], "Advanced")
            self.assertEqual(loaded["risk_preference"], "Conservative")


if __name__ == "__main__":
    unittest.main()
