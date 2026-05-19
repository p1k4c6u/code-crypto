"""Backtest performance metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd


def performance_metrics(
    returns: pd.Series,
    benchmark_returns: pd.Series | None = None,
    exposure: pd.Series | None = None,
    periods_per_year: int = 365,
) -> dict[str, float]:
    """Calculate common strategy performance metrics."""

    r = returns.fillna(0.0)
    equity = (1 + r).cumprod()
    total_return = float(equity.iloc[-1] - 1) if len(equity) else 0.0
    ann_return = float(equity.iloc[-1] ** (periods_per_year / max(len(r), 1)) - 1) if len(equity) else 0.0
    ann_vol = float(r.std(ddof=0) * np.sqrt(periods_per_year))
    downside = r[r < 0].std(ddof=0) * np.sqrt(periods_per_year)
    sharpe = float(ann_return / ann_vol) if ann_vol > 0 else 0.0
    sortino = float(ann_return / downside) if downside and downside > 0 else 0.0
    drawdown = equity / equity.cummax() - 1
    max_drawdown = float(drawdown.min()) if len(drawdown) else 0.0
    calmar = float(ann_return / abs(max_drawdown)) if max_drawdown < 0 else 0.0
    worst_30d = float((1 + r).rolling(30).apply(np.prod, raw=True).sub(1).min()) if len(r) >= 30 else float(r.min())
    metrics = {
        "total_return": total_return,
        "annualized_return": ann_return,
        "annualized_volatility": ann_vol,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "max_drawdown": max_drawdown,
        "calmar_ratio": calmar,
        "worst_30_day_return": worst_30d,
    }
    if exposure is not None:
        exp = exposure.fillna(0.0)
        metrics["turnover"] = float(exp.diff().abs().sum())
        metrics["days_out_of_market"] = float((exp <= 0).sum())
    if benchmark_returns is not None:
        bh = benchmark_returns.fillna(0.0)
        metrics["buy_and_hold_total_return"] = float((1 + bh).prod() - 1)
    return metrics

