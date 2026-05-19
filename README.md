# Crypto Regime Detector MVP

This repository contains a transparent crypto market regime detector for daily BTC research workflows. It classifies conditions into **Bull**, **Neutral**, **Bear**, or **Stress** regimes using a four-layer decision engine:

```text
Market OHLCV + On-chain + Funding + Macro CSVs or synthetic data
        |
        v
Layer 1: 3-state Gaussian HMM on BTC price/volatility features
        |
        v
Layer 2: On-chain and derivatives confirmation scoring
        |
        v
Layer 3: Macro correlation and Kritzman-style turbulence scoring
        |
        v
Layer 4: Transparent weighted ensemble + stress override
        |
        v
Daily regime label, confidence, risk posture, component scores, explanation
```

The MVP is a practical decision engine, not a live trading system. It does not place orders, store API keys, or require paid data providers. Local CSVs can be used when available, and deterministic synthetic data is built in for tests and demos.

The original `heatmap_fade_bot` package is still present in `src/heatmap_fade_bot`; the regime detector lives separately in `src/crypto_regime`.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

During local development without installing the package, prefix commands with `PYTHONPATH=src`.

## Example Commands

Run a synthetic daily classification:

```bash
PYTHONPATH=src python3 examples/run_daily_pipeline.py
```

Run with local CSV files:

```bash
PYTHONPATH=src python3 examples/run_daily_pipeline.py \
  --market-data data/btc.csv \
  --onchain-data data/onchain.csv \
  --funding-data data/funding.csv \
  --macro-data data/macro.csv
```

Run a simple regime exposure backtest:

```bash
PYTHONPATH=src python3 examples/run_backtest.py --every-n-days 30
```

Use a smaller `--every-n-days` value for denser historical reclassification. Larger values are faster for demos because the HMM retrains fewer times.

## Output Schema

```json
{
  "date": "YYYY-MM-DD",
  "asset": "BTC",
  "final_regime": "Bull | Neutral | Bear | Stress",
  "confidence": 0,
  "risk_posture": "Increase risk | Market weight | Reduce risk | Defensive",
  "hmm_state": "Bull | Neutral | Bear",
  "hmm_bull_prob": 0.0,
  "hmm_neutral_prob": 0.0,
  "hmm_bear_prob": 0.0,
  "onchain_score": 0.0,
  "macro_risk_score": 0.0,
  "funding_crowding_score": 0.0,
  "turbulence_percentile": 0.0,
  "explanation": "Plain-English driver summary."
}
```

Score direction is explicit:

- `hmm_score` and `onchain_score` are risk-on scores, where higher is more bullish.
- `macro_risk_score` is risk-off risk, where higher is more turbulent.
- `funding_crowding_score` is crowding risk, where higher means more overheated derivatives positioning.
- The ensemble converts macro risk and funding crowding into risk-on contributions by inversion.

## Data Schema

Market data requires:

```text
date, open, high, low, close, volume, asset
```

On-chain data accepts:

```text
date, mvrv_z, sopr, nvt, puell_multiple, reserve_risk, supply_profit_pct
```

Funding data requires:

```text
date, funding_rate
```

Optional:

```text
open_interest_optional
```

Macro data requires:

```text
date, spx, ndx, dxy, gold, us10y, hyg_or_credit_proxy
```

Optional:

```text
global_m2_optional
```

## Model Details

Layer 1 fits a 3-state diagonal-covariance Gaussian HMM using:

- Daily log returns
- Rolling realized volatility
- Drawdown from trailing high
- Rolling volatility percentile

Raw HMM states are mapped to semantic **Bull**, **Neutral**, and **Bear** labels using state-level return, volatility, drawdown, and volatility percentile means. If there is insufficient history, the HMM layer returns a neutral fallback.

Layer 2 scores on-chain and derivatives conditions with transparent thresholds:

- Capitulation/accumulation diagnostics: MVRV-Z below zero, SOPR below 1, persistently negative funding
- Euphoria/crowding diagnostics: elevated MVRV-Z, overheated funding, elevated Puell Multiple
- Healthy bull confirmation: positive but not extreme MVRV-Z, SOPR above 1, positive but not extreme funding

Layer 3 computes:

- Rolling BTC/SPX correlation
- Rolling BTC/NDX correlation
- Weekly cross-asset returns
- Kritzman-style turbulence via rolling Mahalanobis distance
- Trailing turbulence percentile

Layer 4 uses:

```text
final_regime_score =
  0.40 * hmm_score
+ 0.30 * onchain_score
+ 0.20 * (100 - macro_risk_score)
+ 0.10 * (100 - funding_crowding_score)
```

Regime mapping:

```text
70-100: Bull
40-69:  Neutral
15-39:  Bear
0-14:   Stress
```

Stress override:

```text
turbulence_percentile > 90
and realized_vol_percentile > 85
and BTC/SPX correlation is rising
```

When all three are true, the final regime is **Stress** regardless of score.

## Backtesting

The backtest maps regimes to BTC exposure:

```text
Bull:    100%
Neutral: 50%
Bear:    25%
Stress:  0% by default
```

It compares the regime strategy against buy-and-hold and reports:

- Total return
- Annualized return
- Annualized volatility
- Sharpe ratio
- Sortino ratio
- Max drawdown
- Calmar ratio
- Worst 30-day return
- Turnover
- Days out of market
- Buy-and-hold total return

## Tests

```bash
PYTHONPATH=src python3 -m unittest discover -s tests
```

Tests cover feature calculations, HMM state mapping, HMM probability output, turbulence calculation, ensemble score mapping, stress override behavior, and backtest metrics.

## Known Limitations

- Synthetic data is for demonstration and test repeatability only.
- The HMM is intentionally small and inspectable; it is not a production-grade statistical library.
- Thresholds are configurable but not calibrated to a specific institution’s risk policy.
- Sparse demo backtests classify every N days for speed and forward-fill the regime.
- No live trading, exchange connectivity, or key management is included.
- External providers such as Glassnode, Coin Metrics, CryptoQuant, Binance, Deribit, or institutional feeds can be added later behind the existing CSV/data-loader interfaces.

