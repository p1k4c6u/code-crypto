"""Daily regime pipeline and simple backtest orchestration."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from crypto_regime.backtest.runner import run_exposure_backtest
from crypto_regime.config import RegimeConfig
from crypto_regime.data.market_data import load_market_data
from crypto_regime.data.macro_data import load_macro_data
from crypto_regime.data.onchain_data import load_funding_data, load_onchain_data
from crypto_regime.features.macro_features import cross_asset_weekly_returns, macro_risk_score
from crypto_regime.features.onchain_features import funding_sign_persistence, score_onchain_and_funding
from crypto_regime.features.price_features import add_btc_macro_correlations, add_price_features
from crypto_regime.models.ensemble import ensemble_regime
from crypto_regime.models.hmm_regime import fit_hmm_regime
from crypto_regime.models.turbulence import turbulence_index
from crypto_regime.reporting.explanations import build_explanation


def run_daily_regime(
    market_data: pd.DataFrame | None = None,
    onchain_data: pd.DataFrame | None = None,
    funding_data: pd.DataFrame | None = None,
    macro_data: pd.DataFrame | None = None,
    as_of: str | pd.Timestamp | None = None,
    asset: str = "BTC",
    config: RegimeConfig | None = None,
) -> dict[str, Any]:
    """Run the full daily regime detector and return the primary output schema."""

    cfg = config or RegimeConfig()
    market = market_data if market_data is not None else load_market_data(asset=asset)
    onchain = onchain_data if onchain_data is not None else load_onchain_data(periods=len(market))
    funding = funding_data if funding_data is not None else load_funding_data(periods=len(market))
    macro = macro_data if macro_data is not None else load_macro_data(periods=len(market))

    prepared = _prepare_inputs(market, onchain, funding, macro, cfg)
    as_of_ts = pd.to_datetime(as_of) if as_of is not None else prepared["price"]["date"].max()
    return _run_daily_from_prepared(prepared, as_of_ts, asset, cfg)


def _run_daily_from_prepared(
    prepared: dict[str, pd.DataFrame],
    as_of_ts: pd.Timestamp,
    asset: str,
    cfg: RegimeConfig,
) -> dict[str, Any]:
    """Run one daily classification from already prepared feature tables."""

    price_until = prepared["price"][prepared["price"]["date"] <= as_of_ts]
    if price_until.empty:
        raise ValueError(f"No market data available on or before {as_of_ts.date()}")
    day = price_until.iloc[-1]
    date = day["date"]

    hmm = fit_hmm_regime(prepared["price"], as_of=date, config=cfg.hmm)
    onchain_row = _latest_row(prepared["onchain"], date)
    funding_row = _latest_row(prepared["funding"], date)
    macro_row = _latest_row(prepared["macro"], date)
    onchain_signal = score_onchain_and_funding(onchain_row, funding_row, cfg.scores)
    turbulence_pct = _value(macro_row, "turbulence_percentile")
    btc_spx_corr_change = _value(day, "btc_spx_corr_change")
    macro_score = macro_risk_score(
        macro_row if macro_row is not None else pd.Series(dtype=float),
        turbulence_pct,
        _value(day, "btc_spx_corr"),
        btc_spx_corr_change,
    )
    ensemble = ensemble_regime(
        hmm=hmm,
        onchain_score=onchain_signal.onchain_score,
        macro_risk_score=macro_score,
        funding_crowding_score=onchain_signal.funding_crowding_score,
        turbulence_percentile=turbulence_pct,
        realized_vol_percentile=_value(day, "volatility_percentile"),
        btc_spx_corr_change=btc_spx_corr_change,
        config=cfg.scores,
    )
    explanation = build_explanation(hmm, onchain_signal.fragments, macro_score, turbulence_pct, ensemble)
    return {
        "date": pd.Timestamp(date).strftime("%Y-%m-%d"),
        "asset": asset,
        "final_regime": ensemble.final_regime,
        "confidence": ensemble.confidence,
        "risk_posture": ensemble.risk_posture,
        "hmm_state": hmm.hmm_state,
        "hmm_bull_prob": round(hmm.hmm_bull_prob, 4),
        "hmm_neutral_prob": round(hmm.hmm_neutral_prob, 4),
        "hmm_bear_prob": round(hmm.hmm_bear_prob, 4),
        "onchain_score": round(onchain_signal.onchain_score, 2),
        "macro_risk_score": round(macro_score, 2),
        "funding_crowding_score": round(onchain_signal.funding_crowding_score, 2),
        "turbulence_percentile": None if turbulence_pct is None or np.isnan(turbulence_pct) else round(turbulence_pct, 2),
        "explanation": explanation,
    }


def run_regime_backtest(
    market_data: pd.DataFrame | None = None,
    onchain_data: pd.DataFrame | None = None,
    funding_data: pd.DataFrame | None = None,
    macro_data: pd.DataFrame | None = None,
    asset: str = "BTC",
    config: RegimeConfig | None = None,
    every_n_days: int = 7,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Generate a regime history and run the exposure backtest."""

    cfg = config or RegimeConfig()
    market = market_data if market_data is not None else load_market_data(asset=asset)
    onchain = onchain_data if onchain_data is not None else load_onchain_data(periods=len(market))
    funding = funding_data if funding_data is not None else load_funding_data(periods=len(market))
    macro = macro_data if macro_data is not None else load_macro_data(periods=len(market))
    prepared = _prepare_inputs(market, onchain, funding, macro, cfg)
    usable_dates = prepared["price"].dropna(subset=["log_return"]).iloc[cfg.hmm.min_observations :: every_n_days]["date"]
    outputs = [_run_daily_from_prepared(prepared, date, asset, cfg) for date in usable_dates]
    history_sparse = pd.DataFrame(outputs)
    all_dates = prepared["price"][["date"]].copy()
    history_sparse["date"] = pd.to_datetime(history_sparse["date"])
    history = all_dates.merge(history_sparse[["date", "final_regime", "confidence"]], on="date", how="left")
    history[["final_regime", "confidence"]] = history[["final_regime", "confidence"]].ffill()
    history = history.dropna(subset=["final_regime"]).reset_index(drop=True)
    return run_exposure_backtest(history, market, cfg.backtest)


def _prepare_inputs(
    market: pd.DataFrame,
    onchain: pd.DataFrame,
    funding: pd.DataFrame,
    macro: pd.DataFrame,
    cfg: RegimeConfig,
) -> dict[str, pd.DataFrame]:
    price = add_price_features(market, cfg.features)
    macro_returns = cross_asset_weekly_returns(macro, cfg.features)
    turbulence = turbulence_index(macro_returns, cfg.features)
    macro_full = macro_returns.merge(turbulence, on="date", how="left")
    price = add_btc_macro_correlations(price, macro, cfg.features)
    funding_full = funding_sign_persistence(funding, cfg.features)
    return {
        "price": price,
        "onchain": onchain.sort_values("date").copy(),
        "funding": funding_full,
        "macro": macro_full,
    }


def _latest_row(df: pd.DataFrame, date: pd.Timestamp) -> pd.Series | None:
    rows = df[df["date"] <= date]
    if rows.empty:
        return None
    return rows.iloc[-1]


def _value(row: pd.Series | None, column: str) -> float | None:
    if row is None or column not in row or pd.isna(row[column]):
        return None
    return float(row[column])
