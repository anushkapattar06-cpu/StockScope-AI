import unittest

import numpy as np
import pandas as pd

from risk_model import RISK_CATEGORIES, train_random_forest_risk


def _features(session_count: int) -> pd.DataFrame:
    generator = np.random.default_rng(42)
    regime_volatility = np.repeat(
        np.array([0.004, 0.015, 0.035, 0.008, 0.028, 0.005]),
        int(np.ceil(session_count / 6)),
    )[:session_count]
    returns = generator.normal(0, regime_volatility)
    close = pd.Series(100 * np.cumprod(1 + returns))
    dates = pd.date_range("2020-01-01", periods=session_count, freq="B")
    daily_returns = close.pct_change()
    ema_12 = close.ewm(span=12, adjust=False).mean()
    ema_26 = close.ewm(span=26, adjust=False).mean()
    rolling_mean = close.rolling(20, min_periods=20).mean()
    rolling_std = close.rolling(20, min_periods=20).std()
    features = pd.DataFrame(
        {
            "Close": close.to_numpy(),
            "Daily_Return": daily_returns.to_numpy(),
            "Log_Return": np.log(close).diff().to_numpy(),
            "SMA_20": close.rolling(20, min_periods=20).mean().to_numpy(),
            "SMA_50": close.rolling(50, min_periods=50).mean().to_numpy(),
            "EMA_20": close.ewm(span=20, adjust=False).mean().to_numpy(),
            "RSI_14": np.full(session_count, 50.0),
            "MACD": (ema_12 - ema_26).to_numpy(),
            "MACD_Signal": (ema_12 - ema_26).ewm(span=9, adjust=False).mean().to_numpy(),
            "BB_Upper": (rolling_mean + 2 * rolling_std).to_numpy(),
            "BB_Lower": (rolling_mean - 2 * rolling_std).to_numpy(),
            "Volatility_20": (
                daily_returns.rolling(20, min_periods=20).std() * np.sqrt(252)
            ).to_numpy(),
        },
        index=dates,
    )
    return features


class RandomForestRiskTests(unittest.TestCase):
    def test_returns_holdout_outputs_and_latest_prediction(self) -> None:
        result = train_random_forest_risk(_features(600))

        self.assertIn(result.latest_prediction, RISK_CATEGORIES)
        self.assertEqual(result.confusion.shape, (3, 3))
        self.assertEqual(int(result.confusion.sum()), result.test_size)
        self.assertEqual(sum(result.distribution.values()), result.test_size)
        self.assertEqual(len(result.actual), len(result.predicted))
        self.assertEqual(len(result.test_dates), result.test_size)
        self.assertEqual(set(result.per_class_metrics), set(RISK_CATEGORIES))
        self.assertEqual(set(result.baseline_metrics), {"accuracy", "precision", "recall", "f1"})
        self.assertEqual(result.fold_count, len(result.train_sizes))
        self.assertAlmostEqual(sum(result.latest_probabilities.values()), 1.0)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in result.metrics.values()))

    def test_rejects_insufficient_chronological_history(self) -> None:
        with self.assertRaisesRegex(ValueError, "At least 480 complete labeled sessions"):
            train_random_forest_risk(_features(80))


if __name__ == "__main__":
    unittest.main()
