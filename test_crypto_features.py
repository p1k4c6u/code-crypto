import unittest

import numpy as np
import pandas as pd

from crypto_regime.config import FeatureConfig
from crypto_regime.features.onchain_features import funding_sign_persistence
from crypto_regime.features.price_features import add_price_features, rolling_percentile


class CryptoFeatureTests(unittest.TestCase):
    def test_price_features_calculate_returns_vol_and_drawdown(self):
        df = pd.DataFrame(
            {
                "date": pd.date_range("2024-01-01", periods=40),
                "open": np.arange(40) + 100,
                "high": np.arange(40) + 101,
                "low": np.arange(40) + 99,
                "close": np.linspace(100, 120, 40),
                "volume": 1_000,
                "asset": "BTC",
            }
        )
        out = add_price_features(df, FeatureConfig(realized_vol_window=5, drawdown_window=10, volatility_percentile_window=10))
        self.assertIn("log_return", out)
        self.assertIn("realized_vol", out)
        self.assertIn("drawdown", out)
        self.assertGreater(out["realized_vol"].dropna().iloc[-1], 0)
        self.assertAlmostEqual(out["drawdown"].iloc[-1], 0.0)

    def test_rolling_percentile_uses_trailing_rank(self):
        series = pd.Series([1, 2, 3, 4, 5], dtype=float)
        pct = rolling_percentile(series, window=5)
        self.assertAlmostEqual(pct.iloc[-1], 100.0)

    def test_funding_sign_persistence(self):
        funding = pd.DataFrame(
            {"date": pd.date_range("2024-01-01", periods=5), "funding_rate": [-1, -2, 1, -1, -1]}
        )
        out = funding_sign_persistence(funding, FeatureConfig(funding_persistence_window=5))
        self.assertAlmostEqual(out["negative_funding_persistence"].iloc[-1], 0.8)


if __name__ == "__main__":
    unittest.main()

