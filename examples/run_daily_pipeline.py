"""Run the daily crypto regime detector."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from crypto_regime.data.market_data import load_market_data
from crypto_regime.data.macro_data import load_macro_data
from crypto_regime.data.onchain_data import load_funding_data, load_onchain_data
from crypto_regime.pipeline import run_daily_regime


def main() -> None:
    parser = argparse.ArgumentParser(description="Run daily crypto regime classification.")
    parser.add_argument("--market-data", type=Path, default=None)
    parser.add_argument("--onchain-data", type=Path, default=None)
    parser.add_argument("--funding-data", type=Path, default=None)
    parser.add_argument("--macro-data", type=Path, default=None)
    parser.add_argument("--as-of", default=None)
    parser.add_argument("--asset", default="BTC")
    args = parser.parse_args()

    market = load_market_data(args.market_data, asset=args.asset)
    onchain = load_onchain_data(args.onchain_data, periods=len(market))
    funding = load_funding_data(args.funding_data, periods=len(market))
    macro = load_macro_data(args.macro_data, periods=len(market))
    output = run_daily_regime(market, onchain, funding, macro, as_of=args.as_of, asset=args.asset)
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()

