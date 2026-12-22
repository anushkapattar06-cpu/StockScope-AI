"""Tests for multi-company comparative & 5-year investment chatbot intelligence."""

from __future__ import annotations

import unittest

from services.gemini_assistant import (
    _enrich_context_for_question,
    generate_local_grounded_reply,
)


class ChatbotComparisonTests(unittest.TestCase):
    def test_six_comparative_questions_local_and_context(self) -> None:
        cases = [
            (
                "Should I buy TCS or Reliance shares for maximum profit in the next five years?",
                ("TCS.NS", "RELIANCE.NS"),
                ("10 business days", "5 years", "Company Comparison Table", "Reasoned Conclusion"),
            ),
            (
                "Compare TCS and Reliance based on historical performance and risk.",
                ("TCS.NS", "RELIANCE.NS"),
                ("1Y Return", "20D Volatility", "Key Risks", "Short-Term Model Forecast Comparison"),
            ),
            (
                "Which company has better growth potential?",
                ("RELIANCE.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"),
                ("Growth Opportunities", "Rev Growth", "Reasoned Conclusion"),
            ),
            (
                "If I invest ₹50,000, how could I compare these companies?",
                ("RELIANCE.NS", "TCS.NS", "INFY.NS", "BAJFINANCE.NS"),
                ("Practical allocation note", "Company Comparison Table", "Uncertainty & Investment-Risk Disclaimer"),
            ),
            (
                "Is Reliance more profitable than TCS?",
                ("RELIANCE.NS", "TCS.NS"),
                ("net profit margin", "TCS", "RELIANCE"),
            ),
            (
                "Compare Infosys and TCS.",
                ("INFY.NS", "TCS.NS"),
                ("Company Comparison Table", "INFY.NS", "TCS.NS", "Hybrid Ensemble"),
            ),
        ]

        for question, expected_syms, expected_phrases in cases:
            with self.subTest(question=question):
                enriched = _enrich_context_for_question(question, {"active_page": "AI Insights"})
                comp = enriched.get("companies_comparison_data") or {}
                for sym in expected_syms:
                    self.assertIn(sym, comp)
                    self.assertIn("latest_close", comp[sym])
                    self.assertIn("risk", comp[sym])
                    self.assertIn("forecast_10d", comp[sym])

                reply = generate_local_grounded_reply(question, enriched)
                for phrase in expected_phrases:
                    self.assertIn(phrase, reply, f"Missing '{phrase}' for question: {question}")


if __name__ == "__main__":
    unittest.main()
