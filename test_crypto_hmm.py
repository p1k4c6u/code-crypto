import unittest

import numpy as np
import pandas as pd

from crypto_regime.models.hmm_regime import HMM_FEATURES, fit_hmm_regime, map_states_to_semantics


class HMMRegimeTests(unittest.TestCase):
    def test_state_mapping_assigns_bull_and_bear(self):
        df = pd.DataFrame(
            {
                "log_return": [0.004] * 20 + [0.0] * 20 + [-0.006] * 20,
                "realized_vol": [0.35] * 20 + [0.25] * 20 + [0.8] * 20,
                "drawdown": [-0.02] * 20 + [-0.05] * 20 + [-0.35] * 20,
                "volatility_percentile": [45] * 20 + [30] * 20 + [95] * 20,
            }
        )
        probs = np.zeros((60, 3))
        probs[:20, 0] = 1
        probs[20:40, 1] = 1
        probs[40:, 2] = 1
        mapping = map_states_to_semantics(df[HMM_FEATURES], probs)
        self.assertEqual(mapping[0], "Bull")
        self.assertEqual(mapping[2], "Bear")
        self.assertEqual(mapping[1], "Neutral")

    def test_fit_hmm_returns_probabilities(self):
        rng = np.random.default_rng(7)
        n = 180
        returns = np.r_[rng.normal(0.002, 0.02, 60), rng.normal(0.0, 0.015, 60), rng.normal(-0.003, 0.05, 60)]
        close = 100 * np.exp(np.cumsum(returns))
        df = pd.DataFrame(
            {
                "date": pd.date_range("2022-01-01", periods=n),
                "open": close,
                "high": close * 1.01,
                "low": close * 0.99,
                "close": close,
                "volume": 1_000,
                "asset": "BTC",
            }
        )
        from crypto_regime.features.price_features import add_price_features
        from crypto_regime.config import FeatureConfig, HMMConfig

        features = add_price_features(df, FeatureConfig(realized_vol_window=10, volatility_percentile_window=30))
        result = fit_hmm_regime(features, config=HMMConfig(min_observations=60, max_iter=10))
        self.assertAlmostEqual(result.hmm_bull_prob + result.hmm_neutral_prob + result.hmm_bear_prob, 1.0, places=5)
        self.assertIn(result.hmm_state, {"Bull", "Neutral", "Bear"})


if __name__ == "__main__":
    unittest.main()

