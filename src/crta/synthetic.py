"""A synthetic market whose regimes really do set the next return: the positive control.

Four regimes, in the order of ``crta.regime.REGIMES``, follow a sticky Markov chain. Each
bar's log return is drawn from the current regime's normal distribution. The forward
filter with the true parameters gives the best causal regime probability any labeller
could produce, so an agent fed those probabilities has a real, legitimate edge.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crta.regime import REGIMES

BAR = pd.Timedelta(hours=4)
START = pd.Timestamp("2021-01-01", tz="UTC")


@dataclass(frozen=True)
class RegimeMarket:
    """Per-regime mean and standard deviation of the log return and mean duration in bars.

    A regime is left with probability 1 / duration per bar, to one of the others at random,
    so each regime's share of time is proportional to its duration.
    """

    mu: tuple[float, ...]
    sigma: tuple[float, ...]
    duration: tuple[float, ...]

    def __post_init__(self) -> None:
        k = len(REGIMES)
        if not len(self.mu) == len(self.sigma) == len(self.duration) == k:
            raise ValueError(f"need {k} means, standard deviations and durations, in the order {REGIMES}")
        if min(self.sigma) <= 0.0:
            raise ValueError("standard deviations must be positive")
        if min(self.duration) <= 1.0:
            raise ValueError("mean durations must exceed one bar")

    @property
    def share(self) -> np.ndarray:
        d = np.asarray(self.duration, dtype=float)
        return d / d.sum()


# Fixed before any agent was trained on it. Order: bull, bear, calm, crisis.
# - Crises are short and rare (7% of bars), like the 3.8% of the BTC labels.
# - Over eight 12,544-bar paths (seeds 100-107) the regime rule on filtered probabilities
#   averages an annualised Sharpe ratio of 2.2 (1.7 to 2.9), buy-and-hold 0.7 and
#   eight-week momentum 0.5: a clear edge, but one the agent has to learn.
# - The mean-variance order mu / sigma^2 runs calm, bull, bear, crisis.
DEFAULT_MARKET = RegimeMarket(
    mu=(0.0005, -0.00035, 0.00018, -0.0015),
    sigma=(0.009, 0.011, 0.005, 0.020),
    duration=(200.0, 150.0, 200.0, 40.0),
)
# The path used by the study, fixed before it was looked at.
STUDY_SEED = 2027


def transition_matrix(duration, k: int | None = None) -> np.ndarray:
    """Stay with probability 1 - 1/duration; otherwise move to another state uniformly."""
    d = np.asarray(duration, dtype=float).reshape(-1)
    if k is not None and len(d) == 1:
        d = np.full(int(k), d[0])
    stay = 1.0 - 1.0 / d
    k = len(d)
    P = ((1.0 - stay) / (k - 1))[:, None] * np.ones((k, k))
    np.fill_diagonal(P, stay)
    return P


def simulate_market(n: int, spec: RegimeMarket = DEFAULT_MARKET, seed: int = 0, start_price: float = 30000.0) -> tuple[pd.DataFrame, np.ndarray]:
    """``n`` four-hour candles and the regime index of each bar.

    The return into bar t is drawn from the regime of bar t. Highs and lows wrap the open
    and close; volume is constant because no feature uses it.
    """
    rng = np.random.default_rng(seed)
    k = len(REGIMES)
    P = transition_matrix(spec.duration)
    states = np.empty(n, dtype=int)
    states[0] = rng.choice(k, p=spec.share)
    draws = rng.random(n)
    cum = np.cumsum(P, axis=1)
    for t in range(1, n):
        states[t] = min(int(np.searchsorted(cum[states[t - 1]], draws[t])), k - 1)
    mu = np.asarray(spec.mu)[states]
    sigma = np.asarray(spec.sigma)[states]
    log_ret = rng.normal(mu, sigma)
    log_ret[0] = 0.0
    close = start_price * np.exp(np.cumsum(log_ret))
    open_ = np.concatenate([[start_price], close[:-1]])
    wick = np.abs(rng.normal(0.0, 0.5, size=(2, n))) * sigma
    high = np.maximum(open_, close) * (1.0 + wick[0])
    low = np.minimum(open_, close) * (1.0 - wick[1])
    ohlcv = pd.DataFrame(
        {
            "timestamp": pd.date_range(START, periods=n, freq=BAR),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": np.ones(n),
        }
    )
    return ohlcv, states


def filtered_probs(log_ret, spec: RegimeMarket = DEFAULT_MARKET) -> np.ndarray:
    """P(regime at t | returns up to t) from the forward filter with the true parameters.

    A missing return (the first bar) leaves the prediction unchanged.
    """
    r = np.asarray(log_ret, dtype=float)
    k = len(REGIMES)
    P = transition_matrix(spec.duration)
    mu = np.asarray(spec.mu)
    sd = np.asarray(spec.sigma)
    out = np.empty((len(r), k))
    belief = spec.share.copy()
    for t, x in enumerate(r):
        prior = belief @ P if t > 0 else belief
        if np.isfinite(x):
            log_lik = -0.5 * ((x - mu) / sd) ** 2 - np.log(sd)
            post = prior * np.exp(log_lik - log_lik.max())
            belief = post / post.sum()
        else:
            belief = prior
        out[t] = belief
    return out


def window_smoothed_probs(log_ret, spec: RegimeMarket = DEFAULT_MARKET, window: int = 42) -> np.ndarray:
    """Forward-backward smoothing inside consecutive ``window``-bar windows: the original leak.

    Bar t sees every later bar of its own window, as the published tracker's per-window
    predict_proba did. Each window starts from the causal filtered belief, so the last bar
    of a window equals the filtered probability and no bar sees past its window's end.
    """
    r = np.asarray(log_ret, dtype=float)
    k = len(REGIMES)
    P = transition_matrix(spec.duration)
    mu = np.asarray(spec.mu)
    sd = np.asarray(spec.sigma)
    lik = np.ones((len(r), k))
    ok = np.isfinite(r)
    log_lik = -0.5 * ((r[ok, None] - mu) / sd) ** 2 - np.log(sd)
    lik[ok] = np.exp(log_lik - log_lik.max(axis=1, keepdims=True))
    filtered = filtered_probs(r, spec)
    out = filtered.copy()
    for start in range(0, len(r), int(window)):
        end = min(start + int(window), len(r))
        beta = np.ones(k)
        for t in range(end - 2, start - 1, -1):
            beta = P @ (lik[t + 1] * beta)
            beta /= beta.sum()
            post = filtered[t] * beta
            out[t] = post / post.sum()
    return out
