"""Market data loading and synthetic data generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MARKET_COLUMNS = ["date", "open", "high", "low", "close", "volume", "asset"]


def load_market_data(path: str | Path | None = None, asset: str = "BTC") -> pd.DataFrame:
    """Load OHLCV market data from CSV or generate deterministic sample data."""

    if path is None:
        return generate_synthetic_market_data(asset=asset)
    df = pd.read_csv(path)
    missing = set(MARKET_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Market data missing required columns: {sorted(missing)}")
    return _clean_market_data(df)


def _clean_market_data(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = out.sort_values("date").drop_duplicates(["date", "asset"], keep="last")
    numeric_cols = ["open", "high", "low", "close", "volume"]
    out[numeric_cols] = out[numeric_cols].apply(pd.to_numeric, errors="coerce")
    return out.dropna(subset=["date", "close"]).reset_index(drop=True)


def generate_synthetic_market_data(
    start: str = "2018-01-01",
    periods: int = 2200,
    asset: str = "BTC",
    seed: int = 42,
) -> pd.DataFrame:
    """Create sample BTC-like OHLCV data with bull, bear, and stress episodes."""

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=periods, freq="D")
    regimes = np.resize(np.repeat([0, 1, 2, 1], [450, 350, 220, 300]), periods)
    mu = np.choose(regimes, [0.0018, 0.0001, -0.0025])
    sigma = np.choose(regimes, [0.025, 0.035, 0.065])
    shock = rng.normal(mu, sigma)
    shock[periods // 2 : periods // 2 + 20] += rng.normal(-0.035, 0.08, 20)
    close = 7000 * np.exp(np.cumsum(shock))
    intraday = np.abs(rng.normal(0.0, 0.018, periods))
    open_ = close / np.exp(rng.normal(0.0, 0.01, periods))
    high = np.maximum(open_, close) * (1 + intraday)
    low = np.minimum(open_, close) * (1 - intraday)
    volume = rng.lognormal(mean=16.0, sigma=0.45, size=periods)
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
            "asset": asset,
        }
    )

