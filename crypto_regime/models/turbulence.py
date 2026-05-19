"""Kritzman-style cross-asset turbulence index."""

from __future__ import annotations

import numpy as np
import pandas as pd

from crypto_regime.config import FeatureConfig


def turbulence_index(
    returns: pd.DataFrame,
    config: FeatureConfig | None = None,
    date_col: str = "date",
) -> pd.DataFrame:
    """Calculate rolling Mahalanobis-distance turbulence and trailing percentile."""

    cfg = config or FeatureConfig()
    df = returns.sort_values(date_col).copy()
    feature_cols = [c for c in df.columns if c != date_col and c.endswith("_weekly_return")]
    if not feature_cols:
        raise ValueError("No weekly return columns found for turbulence calculation")
    values = df[feature_cols].to_numpy(dtype=float)
    turb = np.full(len(df), np.nan)
    for i in range(cfg.turbulence_window, len(df)):
        hist = values[i - cfg.turbulence_window : i]
        current = values[i]
        if np.isnan(current).any():
            continue
        hist = hist[~np.isnan(hist).any(axis=1)]
        if len(hist) < max(30, len(feature_cols) + 5):
            continue
        mean = hist.mean(axis=0)
        cov = np.cov(hist, rowvar=False)
        inv_cov = np.linalg.pinv(cov)
        diff = current - mean
        turb[i] = float(diff.T @ inv_cov @ diff)
    df["turbulence"] = turb
    df["turbulence_percentile"] = _rolling_percentile(df["turbulence"], cfg.turbulence_percentile_window)
    return df[[date_col, "turbulence", "turbulence_percentile"]]


def _rolling_percentile(series: pd.Series, window: int) -> pd.Series:
    def _pct(values: np.ndarray) -> float:
        latest = values[-1]
        valid = values[~np.isnan(values)]
        if np.isnan(latest) or len(valid) == 0:
            return np.nan
        return float((valid <= latest).mean() * 100)

    return series.rolling(window, min_periods=max(20, min(window, 60))).apply(_pct, raw=True)

