"""Tests verifying chatbot 5-year historical stats match the Stock Analysis dashboard."""

from __future__ import annotations

from datetime import date, timedelta
import unittest
from unittest.mock import patch

import pandas as pd

from services.analysis_pipeline import compute_quote_snapshot
from services.database import load_historical_prices
from services.gemini_assistant import ask_stockscope_assistant


class ChatbotFiveYearHistoryTests(unittest.TestCase):
    def test_reliance_and_tcs_five_year_answers_match_dashboard(self) -> None:
        cutoff = pd.Timestamp(date.today() - timedelta(days=5 * 365))
        df_rel_all = load_historical_prices("RELIANCE.NS")
        df_rel = df_rel_all.loc[df_rel_all.index >= cutoff]
        snap_rel = compute_quote_snapshot("RELIANCE.NS", df_rel)

        first_c = float(df_rel["Close"].iloc[0])
        ret_rel = ((snap_rel.latest_close / first_c) - 1.0) * 100.0

        active_ctx = {
            "active_page": "Stock Analysis",
            "active_stock": {
                "symbol": "RELIANCE.NS",
                "name": snap_rel.company_name,
                "currency": "₹",
                "as_of_date": str(snap_rel.as_of_date),
                "history_start_date": str(pd.Timestamp(df_rel.index[0]).date()),
                "history_end_date": str(snap_rel.as_of_date),
                "session_count": snap_rel.session_count,
                "period_low": round(snap_rel.period_low, 2),
                "period_high": round(snap_rel.period_high, 2),
                "first_close": round(first_c, 2),
                "latest_close": round(snap_rel.latest_close, 2),
                "total_return_pct": round(ret_rel, 2),
            },
        }

        qs = [
            ("What is the five-year price range of Reliance?", [f"{snap_rel.period_low:,.2f}", f"{snap_rel.period_high:,.2f}"]),
            ("How many trading sessions are available?", [f"{snap_rel.session_count:,}"]),
            ("What was Reliance's highest historical price?", [f"{snap_rel.period_high:,.2f}"]),
            ("How much has Reliance changed over five years?", [f"{ret_rel:+.2f}%"]),
            ("Compare TCS and Reliance over five years.", ["TCS.NS", "RELIANCE.NS", f"{snap_rel.session_count:,}"]),
        ]

        history: list[dict[str, str]] = []
        with patch("services.gemini_assistant.resolve_gemini_api_key", return_value=None):
            for q, expected in qs:
                with self.subTest(question=q):
                    reply = ask_stockscope_assistant(q, history, active_ctx)
                    for token in expected:
                        self.assertIn(token, reply.text, f"Missing '{token}' in reply to: {q}")
                    history.append({"role": "user", "content": q})
                    history.append({"role": "assistant", "content": reply.text})


if __name__ == "__main__":
    unittest.main()
