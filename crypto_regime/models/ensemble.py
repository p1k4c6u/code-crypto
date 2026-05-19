"""Transparent ensemble scoring and regime mapping."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from crypto_regime.config import ScoreConfig
from crypto_regime.models.hmm_regime import HMMRegimeResult


RISK_POSTURE = {
    "Bull": "Increase risk",
    "Neutral": "Market weight",
    "Bear": "Reduce risk",
    "Stress": "Defensive",
}


@dataclass(frozen=True)
class EnsembleResult:
    """Final daily regime decision."""

    final_regime: str
    confidence: int
    risk_posture: str
    final_score: float
    stress_override: bool


def classify_regime_from_score(score: float) -> str:
    """Map risk-on score to Bull, Neutral, Bear, or Stress."""

    if score >= 70:
        return "Bull"
    if score >= 40:
        return "Neutral"
    if score >= 15:
        return "Bear"
    return "Stress"


def ensemble_regime(
    hmm: HMMRegimeResult,
    onchain_score: float,
    macro_risk_score: float,
    funding_crowding_score: float,
    turbulence_percentile: float | None,
    realized_vol_percentile: float | None,
    btc_spx_corr_change: float | None,
    config: ScoreConfig | None = None,
) -> EnsembleResult:
    """Combine component scores into a final transparent regime classification."""

    cfg = config or ScoreConfig()
    macro_risk_on = 100.0 - np.clip(macro_risk_score, 0, 100)
    funding_risk_on = 100.0 - np.clip(funding_crowding_score, 0, 100)
    final_score = (
        cfg.hmm_weight * hmm.hmm_score
        + cfg.onchain_weight * np.clip(onchain_score, 0, 100)
        + cfg.macro_weight * macro_risk_on
        + cfg.funding_weight * funding_risk_on
    )
    regime = classify_regime_from_score(final_score)
    stress_override = _stress_override(
        turbulence_percentile,
        realized_vol_percentile,
        btc_spx_corr_change,
        cfg,
    )
    if stress_override:
        regime = "Stress"
    confidence = _confidence(regime, final_score, stress_override)
    return EnsembleResult(
        final_regime=regime,
        confidence=confidence,
        risk_posture=RISK_POSTURE[regime],
        final_score=float(np.clip(final_score, 0, 100)),
        stress_override=stress_override,
    )


def _stress_override(
    turbulence_percentile: float | None,
    realized_vol_percentile: float | None,
    btc_spx_corr_change: float | None,
    cfg: ScoreConfig,
) -> bool:
    if turbulence_percentile is None or realized_vol_percentile is None or btc_spx_corr_change is None:
        return False
    return (
        not np.isnan(turbulence_percentile)
        and not np.isnan(realized_vol_percentile)
        and not np.isnan(btc_spx_corr_change)
        and turbulence_percentile > cfg.stress_turbulence_percentile
        and realized_vol_percentile > cfg.stress_realized_vol_percentile
        and btc_spx_corr_change > 0
    )


def _confidence(regime: str, final_score: float, stress_override: bool) -> int:
    if stress_override:
        return 90
    anchors = {"Bull": 85.0, "Neutral": 55.0, "Bear": 27.0, "Stress": 7.0}
    distance = abs(final_score - anchors[regime])
    return int(np.clip(55 + distance * 1.5, 50, 95))

