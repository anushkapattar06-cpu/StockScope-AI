"""Verification suite for all 15 conversational, educational, comparison, and portfolio chatbot cases."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from services.gemini_assistant import ask_stockscope_assistant


class ChatbotFifteenQuestionsTests(unittest.TestCase):
    def test_all_fifteen_questions_local_mode_and_memory(self) -> None:
        portfolio_ctx = {
            "active_page": "AI Insights",
            "portfolio": {
                "holdings_count": 2,
                "risk_preference": "Moderate",
                "total_invested_fmt": "₹50,000.00",
                "total_value_fmt": "₹52,400.00",
                "unrealized_pnl_fmt": "+₹2,400.00",
                "unrealized_pnl_pct": 4.8,
                "remaining_budget_fmt": "₹200,000.00",
            },
        }

        cases = [
            ("1. Hi.", "Hi.", ("StockScope AI",)),
            ("2. How are you?", "How are you?", ("ready to help",)),
            ("3. What can you do?", "What can you do?", ("General Market Education", "Random Forest")),
            ("4. Explain the stock market.", "Explain the stock market.", ("NSE", "shares")),
            ("5. What is one share?", "What is one share?", ("ownership", "shareholder")),
            ("6. What is LSTM?", "What is LSTM?", ("Long Short-Term Memory", "60 trading days")),
            ("7. What is Random Forest?", "What is Random Forest?", ("decision trees", "14 technical indicators")),
            ("8. What accuracy did our models achieve?", "What accuracy did our models achieve?", ("MAE", "RMSE", "R²", "RELIANCE.NS")),
            ("9. Compare TCS and Reliance.", "Compare TCS and Reliance.", ("TCS.NS", "RELIANCE.NS", "Company Comparison Table")),
            ("10. Five-year growth follow-up", "Which stock has better five-year growth potential?", ("TCS.NS", "RELIANCE.NS", "10 business days")),
            ("11. Invest ₹50k in TCS or Reliance", "Should I invest ₹50,000 in TCS or Reliance?", ("TCS.NS", "RELIANCE.NS", "Practical allocation note")),
            ("12. Is Reliance profitable?", "Is Reliance profitable?", ("RELIANCE.NS Financial Health", "Net Profit")),
            ("13. What is my portfolio value?", "What is my portfolio value?", ("₹52,400.00", "₹50,000.00")),
            ("14. Lower volatility follow-up", "Which company has lower volatility?", ("TCS", "RELIANCE", "annualized volatility")),
            ("15. Thank you.", "Thank you.", ("welcome",)),
        ]

        history: list[dict[str, str]] = []
        with patch("services.gemini_assistant.resolve_gemini_api_key", return_value=None):
            for label, q, expected_phrases in cases:
                with self.subTest(case=label):
                    reply = ask_stockscope_assistant(q, history, portfolio_ctx)
                    self.assertEqual(reply.mode, "local_fallback")
                    for phrase in expected_phrases:
                        self.assertIn(phrase, reply.text, f"{label} missing '{phrase}'")
                    history.append({"role": "user", "content": q})
                    history.append({"role": "assistant", "content": reply.text})


if __name__ == "__main__":
    unittest.main()
