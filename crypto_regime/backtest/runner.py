"""Regime exposure backtest runner."""

from __future__ import annotations

import pandas as pd

from crypto_regime.backtest.exposure_rules import exposure_for_regime
from crypto_regime.backtest.metrics import performance_metrics
from crypto_regime.config import BacktestConfig


def run_exposure_backtest(
    regime_history: pd.DataFrame,
    market_data: pd.DataFrame,
    config: BacktestConfig | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Backtest regime-based BTC exposure against buy-and-hold."""

    cfg = config or BacktestConfig()
    prices = market_data.sort_values("date")[["date", "close"]].copy()
    prices["btc_return"] = prices["close"].pct_change().fillna(0.0)
    df = prices.merge(regime_history[["date", "final_regime"]], on="date", how="inner")
    df["exposure"] = df["final_regime"].map(lambda x: exposure_for_regime(x, cfg))
    df["strategy_return"] = df["exposure"].shift(1).fillna(0.0) * df["btc_return"]
    df["strategy_equity"] = (1 + df["strategy_return"]).cumprod()
    df["buy_and_hold_equity"] = (1 + df["btc_return"]).cumprod()
    metrics = performance_metrics(
        df["strategy_return"],
        benchmark_returns=df["btc_return"],
        exposure=df["exposure"],
        periods_per_year=cfg.periods_per_year,
    )
    return df, metrics

