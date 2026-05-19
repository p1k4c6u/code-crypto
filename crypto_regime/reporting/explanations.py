"""Human-readable regime explanations."""

from __future__ import annotations

from crypto_regime.models.ensemble import EnsembleResult
from crypto_regime.models.hmm_regime import HMMRegimeResult


def build_explanation(
    hmm: HMMRegimeResult,
    onchain_fragments: list[str],
    macro_risk_score: float,
    turbulence_percentile: float | None,
    ensemble: EnsembleResult,
) -> str:
    """Build a concise plain-English explanation for the daily regime output."""

    state_prob = {
        "Bull": hmm.hmm_bull_prob,
        "Neutral": hmm.hmm_neutral_prob,
        "Bear": hmm.hmm_bear_prob,
    }[hmm.hmm_state]
    macro_text = "Macro turbulence is unavailable"
    if turbulence_percentile is not None:
        macro_text = f"Macro turbulence is at the {_ordinal(turbulence_percentile)} percentile"
    override = " A stress override was applied." if ensemble.stress_override else ""
    onchain_text = " ".join(onchain_fragments[:3])
    return (
        f"HMM indicates a {hmm.hmm_state.lower()} regime with {state_prob:.0%} probability. "
        f"{onchain_text} {macro_text}, with a macro risk score of {macro_risk_score:.0f}. "
        f"The final regime is {ensemble.final_regime} with {ensemble.confidence} confidence.{override}"
    )


def _ordinal(value: float) -> str:
    rounded = int(round(value))
    if 10 <= rounded % 100 <= 20:
        suffix = "th"
    else:
        suffix = {1: "st", 2: "nd", 3: "rd"}.get(rounded % 10, "th")
    return f"{rounded}{suffix}"
