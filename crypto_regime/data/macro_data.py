"""Macro and cross-asset data loading and sample generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

MACRO_COLUMNS = ["date", "spx", "ndx", "dxy", "gold", "us10y", "hyg_or_credit_proxy"]


def load_macro_data(path: str | Path | None = None, periods: int = 2200) -> pd.DataFrame:
    """Load macro CSV data or generate synthetic cross-asset price levels."""

    if path is None:
        return generate_synthetic_macro_data(periods=periods)
    df = pd.read_csv(path)
    missing = set(MACRO_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Macro data missing required columns: {sorted(missing)}")
    df["date"] = pd.to_datetime(df["date"])
    for col in df.columns:
        if col != "date":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    return df.sort_values("date").drop_duplicates("date", keep="last").reset_index(drop=True)


def generate_synthetic_macro_data(
    start: str = "2018-01-01", periods: int = 2200, seed: int = 45
) -> pd.DataFrame:
    """Create deterministic sample macro data with occasional turbulence."""

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, periods=periods, freq="D")
    common = rng.normal(0, 0.006, periods)
    stress_slice = slice(periods // 2, periods // 2 + 45)
    common[stress_slice] += rng.normal(-0.014, 0.018, 45)

    def level(start_value: float, beta: float, vol: float, drift: float = 0.0002) -> np.ndarray:
        ret = drift + beta * common + rng.normal(0, vol, periods)
        return start_value * np.exp(np.cumsum(ret))

    spx = level(2600, 1.0, 0.005)
    ndx = level(6500, 1.25, 0.007)
    dxy = level(95, -0.25, 0.002, 0.00002)
    gold = level(1300, -0.12, 0.004, 0.00008)
    us10y = np.clip(2.5 + np.cumsum(rng.normal(0, 0.015, periods)), 0.1, None)
    hyg = level(85, 0.55, 0.003, 0.00005)
    return pd.DataFrame(
        {
            "date": dates,
            "spx": spx,
            "ndx": ndx,
            "dxy": dxy,
            "gold": gold,
            "us10y": us10y,
            "hyg_or_credit_proxy": hyg,
        }
    )

