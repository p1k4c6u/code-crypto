"""On-chain and derivatives data loading and sample generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ONCHAIN_COLUMNS = ["date", "mvrv_z", "sopr", "nvt", "puell_multiple", "reserve_risk", "supply_profit_pct"]
FUNDING_COLUMNS = ["date", "funding_rate"]


def load_onchain_data(path: str | Path | None = None, periods: int = 2200) -> pd.DataFrame:
    """Load on-chain CSV data or generate sample values."""

    if path is None:
        return generate_synthetic_onchain_data(periods=periods)
    df = pd.read_csv(path)
    if "date" not in df:
        raise ValueError("On-chain data requires a date column")
    df["date"] = pd.to_datetime(df["date"])
    for col in ONCHAIN_COLUMNS[1:]:
        if col in df:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def load_funding_data(path: str | Path | None = None, periods: int = 2200) -> pd.DataFrame:
    """Load funding-rate CSV data or generate sample values."""

    if path is None:
        return generate_synthetic_funding_data(periods=periods)
    df = pd.read_csv(path)
    missing = set(FUNDING_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Funding data missing required columns: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    df["funding_rate"] = pd.to_numeric(df["funding_rate"], errors="coerce")
    if "open_interest_optional" in df:
        df["open_interest_optional"] = pd.to_numeric(df["open_interest_optional"], errors="coerce")
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def generate_synthetic_onchain_data(
    start: str = "2018-01-01", periods: int = 2200, seed: int = 43
) -> pd.DataFrame:
    """Create deterministic on-chain sample data."""

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=periods, freq="D")
    cycle = np.sin(np.linspace(0, 8 * np.pi, periods))
    mvrv_z = 1.0 + 1.4 * cycle + rng.normal(0, 0.25, periods)
    sopr = 1.0 + 0.045 * cycle + rng.normal(0, 0.02, periods)
    nvt = 70 + 22 * cycle + rng.normal(0, 8, periods)
    puell = 1.2 + 0.9 * np.maximum(cycle, -0.5) + rng.normal(0, 0.15, periods)
    reserve_risk = 0.004 + 0.003 * np.maximum(cycle, 0) + rng.normal(0, 0.0008, periods)
    supply_profit = np.clip(0.58 + 0.25 * cycle + rng.normal(0, 0.04, periods), 0, 1)
    return pd.DataFrame(
        {
            "date": dates,
            "mvrv_z": mvrv_z,
            "sopr": sopr,
            "nvt": nvt,
            "puell_multiple": puell,
            "reserve_risk": reserve_risk,
            "supply_profit_pct": supply_profit,
        }
    )


def generate_synthetic_funding_data(
    start: str = "2018-01-01", periods: int = 2200, seed: int = 44
) -> pd.DataFrame:
    """Create deterministic derivatives funding sample data."""

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=periods, freq="D")
    cycle = np.sin(np.linspace(0, 10 * np.pi, periods))
    funding = 0.00012 + 0.00045 * cycle + rng.normal(0, 0.00025, periods)
    open_interest = rng.lognormal(mean=22.0, sigma=0.35, size=periods)
    return pd.DataFrame({"date": dates, "funding_rate": funding, "open_interest_optional": open_interest})

