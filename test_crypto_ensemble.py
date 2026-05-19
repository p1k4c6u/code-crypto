import unittest

from crypto_regime.models.ensemble import classify_regime_from_score, ensemble_regime
from crypto_regime.models.hmm_regime import HMMRegimeResult


class EnsembleTests(unittest.TestCase):
    def test_score_mapping(self):
        self.assertEqual(classify_regime_from_score(80), "Bull")
        self.assertEqual(classify_regime_from_score(55), "Neutral")
        self.assertEqual(classify_regime_from_score(25), "Bear")
        self.assertEqual(classify_regime_from_score(5), "Stress")

    def test_stress_override(self):
        hmm = HMMRegimeResult("Bull", 0.9, 0.1, 0.0, 95, {"Bull": 0.9, "Neutral": 0.1, "Bear": 0})
        result = ensemble_regime(
            hmm,
            onchain_score=80,
            macro_risk_score=20,
            funding_crowding_score=10,
            turbulence_percentile=95,
            realized_vol_percentile=90,
            btc_spx_corr_change=0.2,
        )
        self.assertEqual(result.final_regime, "Stress")
        self.assertTrue(result.stress_override)


if __name__ == "__main__":
    unittest.main()

