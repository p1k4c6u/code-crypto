"""Regime-to-exposure mapping."""

from __future__ import annotations

from crypto_regime.config import BacktestConfig


def exposure_for_regime(regime: str, config: BacktestConfig | None = None) -> float:
    """Return BTC exposure for a regime label."""

    cfg = config or BacktestConfig()
    mapping = {
        "Bull": cfg.bull_exposure,
        "Neutral": cfg.neutral_exposure,
        "Bear": cfg.bear_exposure,
        "Stress": cfg.stress_exposure,
    }
    return float(mapping.get(regime, cfg.neutral_exposure))

