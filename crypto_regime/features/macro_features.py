"""Macro and cross-asset feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_regime.config import FeatureConfig


def cross_asset_weekly_returns(macro_data: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """Calculate weekly log returns for available macro assets."""

    cfg = config or FeatureConfig()
    df = macro_data.sort_values("date").copy()
    for col in df.columns:
        if col == "date":
            continue
        if col == "us10y":
            df[f"{col}_weekly_return"] = df[col].diff(cfg.weekly_return_period)
        else:
            df[f"{col}_weekly_return"] = np.log(df[col]).diff(cfg.weekly_return_period)
    return df


def macro_risk_score(
    row: pd.Series,
    turbulence_percentile: float | None,
    btc_spx_corr: float | None,
    btc_spx_corr_change: float | None,
) -> float:
    """Score macro risk on a 0-100 scale where higher means more turbulence/risk-off."""

    score = 35.0
    if turbulence_percentile is not None and not pd.isna(turbulence_percentile):
        score = 0.65 * score + 0.35 * float(turbulence_percentile)
    if btc_spx_corr is not None and not pd.isna(btc_spx_corr) and btc_spx_corr > 0.45:
        score += 10
    if btc_spx_corr_change is not None and not pd.isna(btc_spx_corr_change) and btc_spx_corr_change > 0:
        score += min(12, btc_spx_corr_change * 30)
    credit_ret = row.get("hyg_or_credit_proxy_weekly_return", np.nan)
    if not pd.isna(credit_ret) and credit_ret < -0.015:
        score += 8
    dxy_ret = row.get("dxy_weekly_return", np.nan)
    if not pd.isna(dxy_ret) and dxy_ret > 0.015:
        score += 6
    return float(np.clip(score, 0, 100))

