"""Price and volatility feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_regime.config import FeatureConfig


def add_price_features(market_data: pd.DataFrame, config: FeatureConfig | None = None) -> pd.DataFrame:
    """Add daily returns, realized volatility, drawdown, and volatility percentile."""

    cfg = config or FeatureConfig()
    df = market_data.sort_values("date").copy()
    df["log_return"] = np.log(df["close"]).diff()
    df["realized_vol"] = df["log_return"].rolling(cfg.realized_vol_window).std() * np.sqrt(365)
    trailing_high = df["close"].rolling(cfg.drawdown_window, min_periods=1).max()
    df["drawdown"] = df["close"] / trailing_high - 1.0
    df["volatility_percentile"] = rolling_percentile(df["realized_vol"], cfg.volatility_percentile_window)
    return df


def rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    """Return the trailing percentile rank of the latest observation on a 0-100 scale."""

    def _pct(values: np.ndarray) -> float:
        latest = values[-1]
        if np.isnan(latest):
            return np.nan
        valid = values[~np.isnan(values)]
        if len(valid) == 0:
            return np.nan
        return float((valid <= latest).mean() * 100)

    return series.rolling(window, min_periods=max(5, min(window, 20))).apply(_pct, raw=True)


def add_btc_macro_correlations(
    price_features: pd.DataFrame, macro_data: pd.DataFrame, config: FeatureConfig | None = None
) -> pd.DataFrame:
    """Add rolling BTC/SPX and BTC/NDX correlations."""

    cfg = config or FeatureConfig()
    btc = price_features[["date", "log_return"]].rename(columns={"log_return": "btc_return"})
    macro = macro_data.sort_values("date").copy()
    macro["spx_return"] = np.log(macro["spx"]).diff()
    macro["ndx_return"] = np.log(macro["ndx"]).diff()
    merged = btc.merge(macro[["date", "spx_return", "ndx_return"]], on="date", how="left")
    merged["btc_spx_corr"] = merged["btc_return"].rolling(cfg.correlation_window).corr(merged["spx_return"])
    merged["btc_ndx_corr"] = merged["btc_return"].rolling(cfg.correlation_window).corr(merged["ndx_return"])
    merged["btc_spx_corr_change"] = merged["btc_spx_corr"].diff(cfg.correlation_window // 2)
    return price_features.merge(
        merged[["date", "btc_spx_corr", "btc_ndx_corr", "btc_spx_corr_change"]], on="date", how="left"
    )

