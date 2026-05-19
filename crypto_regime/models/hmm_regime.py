"""A small inspectable 3-state Gaussian HMM for price regimes."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crypto_regime.config import HMMConfig

HMM_FEATURES = ["log_return", "realized_vol", "drawdown", "volatility_percentile"]


@dataclass(frozen=True)
class HMMRegimeResult:
    """Semantic HMM output for a single as-of date."""

    hmm_state: str
    hmm_bull_prob: float
    hmm_neutral_prob: float
    hmm_bear_prob: float
    hmm_score: float
    state_probabilities: dict[str, float]
    insufficient_data: bool = False


class GaussianHMM:
    """Minimal diagonal-covariance Gaussian HMM trained by Baum-Welch EM."""

    def __init__(self, n_states: int = 3, max_iter: int = 60, tol: float = 1e-4, random_state: int = 7):
        self.n_states = n_states
        self.max_iter = max_iter
        self.tol = tol
        self.random_state = random_state
        self.startprob_: np.ndarray | None = None
        self.transmat_: np.ndarray | None = None
        self.means_: np.ndarray | None = None
        self.vars_: np.ndarray | None = None

    def fit(self, x: np.ndarray) -> "GaussianHMM":
        """Fit the HMM to standardized feature data."""

        if x.ndim != 2 or len(x) < self.n_states * 5:
            raise ValueError("HMM input must be a 2D array with enough rows")
        n, k = x.shape
        labels = self._initial_labels(x)
        self.startprob_ = np.full(self.n_states, 1e-3)
        self.startprob_[labels[0]] = 1.0
        self.startprob_ /= self.startprob_.sum()
        self.transmat_ = np.full((self.n_states, self.n_states), 0.08 / (self.n_states - 1))
        np.fill_diagonal(self.transmat_, 0.92)
        self.means_ = np.vstack([x[labels == s].mean(axis=0) if np.any(labels == s) else x.mean(axis=0) for s in range(self.n_states)])
        self.vars_ = np.vstack([x[labels == s].var(axis=0) + 1e-3 if np.any(labels == s) else x.var(axis=0) + 1e-3 for s in range(self.n_states)])

        previous_ll = -np.inf
        for _ in range(self.max_iter):
            log_b = self._log_emission(x)
            log_alpha, ll = self._forward(log_b)
            log_beta = self._backward(log_b)
            gamma = np.exp(log_alpha + log_beta - ll)
            xi_sum = np.zeros((self.n_states, self.n_states))
            for t in range(n - 1):
                log_xi = (
                    log_alpha[t, :, None]
                    + np.log(self.transmat_ + 1e-12)
                    + log_b[t + 1, None, :]
                    + log_beta[t + 1, None, :]
                    - ll
                )
                xi_sum += np.exp(log_xi)

            weights = gamma.sum(axis=0) + 1e-12
            self.startprob_ = gamma[0] + 1e-6
            self.startprob_ /= self.startprob_.sum()
            self.transmat_ = xi_sum / np.maximum(gamma[:-1].sum(axis=0)[:, None], 1e-12)
            self.transmat_ = np.clip(self.transmat_, 1e-6, 1.0)
            self.transmat_ /= self.transmat_.sum(axis=1, keepdims=True)
            self.means_ = (gamma.T @ x) / weights[:, None]
            for s in range(self.n_states):
                diff = x - self.means_[s]
                self.vars_[s] = (gamma[:, s][:, None] * diff * diff).sum(axis=0) / weights[s] + 1e-3
            if abs(ll - previous_ll) < self.tol:
                break
            previous_ll = ll
        return self

    def smoothed_probabilities(self, x: np.ndarray) -> np.ndarray:
        """Return smoothed state probabilities for each row."""

        log_b = self._log_emission(x)
        log_alpha, ll = self._forward(log_b)
        log_beta = self._backward(log_b)
        return np.exp(log_alpha + log_beta - ll)

    def _initial_labels(self, x: np.ndarray) -> np.ndarray:
        score = x[:, 0] - 0.35 * x[:, 1] + 0.25 * x[:, 2] - 0.10 * x[:, 3]
        quantiles = np.quantile(score, [1 / 3, 2 / 3])
        return np.digitize(score, quantiles)

    def _log_emission(self, x: np.ndarray) -> np.ndarray:
        log_probs = []
        for s in range(self.n_states):
            var = np.maximum(self.vars_[s], 1e-6)
            diff = x - self.means_[s]
            log_det = np.log(var).sum()
            quad = (diff * diff / var).sum(axis=1)
            log_probs.append(-0.5 * (x.shape[1] * np.log(2 * np.pi) + log_det + quad))
        return np.column_stack(log_probs)

    def _forward(self, log_b: np.ndarray) -> tuple[np.ndarray, float]:
        n = len(log_b)
        log_alpha = np.zeros_like(log_b)
        log_alpha[0] = np.log(self.startprob_ + 1e-12) + log_b[0]
        for t in range(1, n):
            log_alpha[t] = log_b[t] + _logsumexp(log_alpha[t - 1, :, None] + np.log(self.transmat_ + 1e-12), axis=0)
        ll = float(_logsumexp(log_alpha[-1], axis=0))
        return log_alpha, ll

    def _backward(self, log_b: np.ndarray) -> np.ndarray:
        n = len(log_b)
        log_beta = np.zeros_like(log_b)
        for t in range(n - 2, -1, -1):
            log_beta[t] = _logsumexp(
                np.log(self.transmat_ + 1e-12) + log_b[t + 1, None, :] + log_beta[t + 1, None, :],
                axis=1,
            )
        return log_beta


def fit_hmm_regime(
    price_features: pd.DataFrame,
    as_of: pd.Timestamp | str | None = None,
    config: HMMConfig | None = None,
) -> HMMRegimeResult:
    """Fit a rolling-window HMM and return semantic state probabilities."""

    cfg = config or HMMConfig()
    as_of_ts = pd.to_datetime(as_of) if as_of is not None else pd.to_datetime(price_features["date"].max())
    df = price_features[pd.to_datetime(price_features["date"]) <= as_of_ts].tail(cfg.rolling_window_days).copy()
    model_df = df.dropna(subset=HMM_FEATURES)
    if len(model_df) < cfg.min_observations:
        return neutral_hmm_result(insufficient_data=True)

    x_raw = model_df[HMM_FEATURES].to_numpy(dtype=float)
    mu = x_raw.mean(axis=0)
    sigma = x_raw.std(axis=0)
    sigma[sigma == 0] = 1.0
    x = (x_raw - mu) / sigma
    model = GaussianHMM(cfg.n_states, cfg.max_iter, cfg.tol, cfg.random_state).fit(x)
    probs = model.smoothed_probabilities(x)
    semantic_map = map_states_to_semantics(model_df, probs, cfg.n_states)
    last_probs = probs[-1]
    semantic_probs = {"Bull": 0.0, "Neutral": 0.0, "Bear": 0.0}
    for raw_state, prob in enumerate(last_probs):
        semantic_probs[semantic_map[raw_state]] += float(prob)
    state = max(semantic_probs, key=semantic_probs.get)
    hmm_score = 100 * semantic_probs["Bull"] + 55 * semantic_probs["Neutral"] + 20 * semantic_probs["Bear"]
    return HMMRegimeResult(
        hmm_state=state,
        hmm_bull_prob=semantic_probs["Bull"],
        hmm_neutral_prob=semantic_probs["Neutral"],
        hmm_bear_prob=semantic_probs["Bear"],
        hmm_score=float(np.clip(hmm_score, 0, 100)),
        state_probabilities=semantic_probs,
    )


def neutral_hmm_result(insufficient_data: bool = False) -> HMMRegimeResult:
    """Return a neutral fallback when there is not enough HMM training data."""

    return HMMRegimeResult(
        hmm_state="Neutral",
        hmm_bull_prob=0.0,
        hmm_neutral_prob=1.0,
        hmm_bear_prob=0.0,
        hmm_score=55.0,
        state_probabilities={"Bull": 0.0, "Neutral": 1.0, "Bear": 0.0},
        insufficient_data=insufficient_data,
    )


def map_states_to_semantics(model_df: pd.DataFrame, probabilities: np.ndarray, n_states: int = 3) -> dict[int, str]:
    """Map raw HMM states to Bull, Neutral, and Bear using weighted feature means."""

    stats = []
    values = model_df[HMM_FEATURES].to_numpy(dtype=float)
    for state in range(n_states):
        weights = probabilities[:, state]
        denom = weights.sum() + 1e-12
        means = (weights[:, None] * values).sum(axis=0) / denom
        ret, vol, drawdown, vol_pct = means
        bull_score = ret * 365 - 0.30 * vol + 0.80 * drawdown - 0.002 * vol_pct
        bear_score = ret * 365 - 0.70 * vol + 1.20 * drawdown - 0.004 * vol_pct
        stats.append((state, bull_score, bear_score))
    bull_state = max(stats, key=lambda x: x[1])[0]
    bear_state = min([s for s in stats if s[0] != bull_state], key=lambda x: x[2])[0]
    return {state: ("Bull" if state == bull_state else "Bear" if state == bear_state else "Neutral") for state in range(n_states)}


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    max_a = np.max(a, axis=axis, keepdims=True)
    stable = np.log(np.exp(a - max_a).sum(axis=axis, keepdims=True)) + max_a
    return np.squeeze(stable, axis=axis)

