"""On-chain and funding scoring."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crypto_regime.config import FeatureConfig, ScoreConfig


@dataclass(frozen=True)
class OnchainSignal:
    """Transparent on-chain and funding signal output."""

    onchain_score: float
    funding_crowding_score: float
    fragments: list[str]


def funding_sign_persistence(
    funding_data: pd.DataFrame, config: FeatureConfig | None = None
) -> pd.DataFrame:
    """Calculate rolling positive and negative funding-rate persistence."""

    cfg = config or FeatureConfig()
    df = funding_data.sort_values("date").copy()
    sign = np.sign(df["funding_rate"].fillna(0.0))
    df["positive_funding_persistence"] = (sign > 0).rolling(cfg.funding_persistence_window).mean()
    df["negative_funding_persistence"] = (sign < 0).rolling(cfg.funding_persistence_window).mean()
    return df


def score_onchain_and_funding(
    onchain_row: pd.Series | None,
    funding_row: pd.Series | None,
    score_config: ScoreConfig | None = None,
) -> OnchainSignal:
    """Score on-chain health as risk-on and derivatives funding as crowding risk."""

    cfg = score_config or ScoreConfig()
    score = 50.0
    crowding = 35.0
    fragments: list[str] = []

    mvrv = _get(onchain_row, "mvrv_z")
    sopr = _get(onchain_row, "sopr")
    puell = _get(onchain_row, "puell_multiple")
    supply_profit = _get(onchain_row, "supply_profit_pct")
    funding = _get(funding_row, "funding_rate")
    positive_persist = _get(funding_row, "positive_funding_persistence")
    negative_persist = _get(funding_row, "negative_funding_persistence")

    if mvrv is not None:
        if mvrv < cfg.mvrv_capitulation:
            score -= 10
            fragments.append("MVRV-Z is below zero, indicating accumulation/capitulation conditions.")
        elif mvrv <= cfg.mvrv_euphoria:
            score += 18
            fragments.append("MVRV-Z is positive but below euphoria thresholds.")
        else:
            score -= min(25, 8 + (mvrv - cfg.mvrv_euphoria) * 6)
            fragments.append("MVRV-Z is elevated, raising late-cycle risk.")

    if sopr is not None:
        if sopr > cfg.sopr_profit_threshold:
            score += 10
            fragments.append("SOPR is above 1, confirming profitable spending.")
        else:
            score -= 10
            fragments.append("SOPR is below 1, showing loss realization.")

    if supply_profit is not None:
        if 0.55 <= supply_profit <= 0.9:
            score += 6
        elif supply_profit > 0.95:
            score -= 8
            fragments.append("Supply in profit is very high, which can coincide with crowded profit taking.")

    if puell is not None and puell > cfg.puell_elevated:
        score -= 12
        crowding += 18
        fragments.append("Puell Multiple is elevated, adding overheating risk.")

    if funding is not None:
        abs_funding = abs(funding)
        if funding > 0:
            crowding += min(35, abs_funding / cfg.funding_extreme * 25)
            if abs_funding < cfg.funding_extreme:
                score += 5
                fragments.append("Funding is positive but not extreme.")
            else:
                score -= 8
                fragments.append("Funding is overheated.")
        elif funding < 0:
            crowding -= min(20, abs_funding / cfg.funding_extreme * 12)
            score -= 4
            fragments.append("Funding is negative, consistent with defensive or capitulation positioning.")

    if positive_persist is not None and positive_persist >= 0.8:
        crowding += 15
    if negative_persist is not None and negative_persist >= 0.8:
        crowding -= 15
        fragments.append("Funding has been persistently negative.")

    return OnchainSignal(
        onchain_score=float(np.clip(score, 0, 100)),
        funding_crowding_score=float(np.clip(crowding, 0, 100)),
        fragments=fragments or ["On-chain and funding inputs are limited, so this layer is neutral."],
    )


def _get(row: pd.Series | None, column: str) -> float | None:
    if row is None or column not in row or pd.isna(row[column]):
        return None
    return float(row[column])

