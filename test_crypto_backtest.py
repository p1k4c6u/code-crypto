import unittest

import pandas as pd

from crypto_regime.backtest.runner import run_exposure_backtest


class BacktestTests(unittest.TestCase):
    def test_backtest_metrics(self):
        dates = pd.date_range("2024-01-01", periods=40)
        market = pd.DataFrame(
            {
                "date": dates,
                "open": range(100, 140),
                "high": range(101, 141),
                "low": range(99, 139),
                "close": range(100, 140),
                "volume": 1_000,
                "asset": "BTC",
            }
        )
        regimes = pd.DataFrame({"date": dates, "final_regime": ["Bull"] * 20 + ["Stress"] * 20})
        equity, metrics = run_exposure_backtest(regimes, market)
        self.assertIn("strategy_return", equity)
        self.assertIn("sharpe_ratio", metrics)
        self.assertGreater(metrics["days_out_of_market"], 0)


if __name__ == "__main__":
    unittest.main()

