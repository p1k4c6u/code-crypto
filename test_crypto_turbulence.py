import unittest

import numpy as np
import pandas as pd

from crypto_regime.config import FeatureConfig
from crypto_regime.features.macro_features import cross_asset_weekly_returns
from crypto_regime.models.turbulence import turbulence_index


class TurbulenceTests(unittest.TestCase):
    def test_turbulence_outputs_percentile(self):
        rng = np.random.default_rng(3)
        n = 180
        df = pd.DataFrame(
            {
                "date": pd.date_range("2023-01-01", periods=n),
                "spx": 100 * np.exp(np.cumsum(rng.normal(0, 0.01, n))),
                "ndx": 100 * np.exp(np.cumsum(rng.normal(0, 0.012, n))),
                "dxy": 100 * np.exp(np.cumsum(rng.normal(0, 0.004, n))),
                "gold": 100 * np.exp(np.cumsum(rng.normal(0, 0.006, n))),
                "us10y": 3 + np.cumsum(rng.normal(0, 0.01, n)),
                "hyg_or_credit_proxy": 100 * np.exp(np.cumsum(rng.normal(0, 0.005, n))),
            }
        )
        weekly = cross_asset_weekly_returns(df)
        out = turbulence_index(weekly, FeatureConfig(turbulence_window=60, turbulence_percentile_window=60))
        self.assertIn("turbulence", out)
        self.assertTrue(out["turbulence"].notna().any())
        self.assertTrue(out["turbulence_percentile"].dropna().between(0, 100).all())


if __name__ == "__main__":
    unittest.main()

