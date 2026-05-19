"""Configuration defaults for the crypto regime detector."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class FeatureConfig:
    """Window lengths used by feature engineering."""

    realized_vol_window: int = 30
    drawdown_window: int = 252
    volatility_percentile_window: int = 252
    correlation_window: int = 60
    funding_persistence_window: int = 7
    weekly_return_period: int = 5
    turbulence_window: int = 252
    turbulence_percentile_window: int = 252


@dataclass(frozen=True)
class HMMConfig:
    """Configuration for the 3-state Gaussian HMM."""

    n_states: int = 3
    rolling_window_days: int = 365 * 5
    min_observations: int = 120
    max_iter: int = 60
    tol: float = 1e-4
    random_state: int = 7


@dataclass(frozen=True)
class ScoreConfig:
    """Transparent scoring thresholds and ensemble weights."""

    mvrv_capitulation: float = 0.0
    mvrv_euphoria: float = 2.0
    sopr_profit_threshold: float = 1.0
    funding_extreme: float = 0.001
    puell_elevated: float = 3.0
    stress_turbulence_percentile: float = 90.0
    stress_realized_vol_percentile: float = 85.0
    hmm_weight: float = 0.40
    onchain_weight: float = 0.30
    macro_weight: float = 0.20
    funding_weight: float = 0.10


@dataclass(frozen=True)
class BacktestConfig:
    """Regime exposure defaults."""

    bull_exposure: float = 1.0
    neutral_exposure: float = 0.5
    bear_exposure: float = 0.25
    stress_exposure: float = 0.0
    periods_per_year: int = 365


@dataclass(frozen=True)
class RegimeConfig:
    """Top-level detector configuration."""

    features: FeatureConfig = FeatureConfig()
    hmm: HMMConfig = HMMConfig()
    scores: ScoreConfig = ScoreConfig()
    backtest: BacktestConfig = BacktestConfig()

