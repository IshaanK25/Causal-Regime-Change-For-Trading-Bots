"""Resampling and multiple-testing statistics for strategy returns.

The deflated Sharpe ratio follows Bailey and Lopez de Prado (2014): the probability that
the true Sharpe ratio beats the largest one expected from ``n_trials`` unskilled trials.
All Sharpe ratios here are per period, not annualised.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, norm, skew

EULER_GAMMA = 0.5772156649015329


def circular_block_indices(n: int, block: int, n_boot: int, rng) -> np.ndarray:
    """Resample indices as runs of ``block`` consecutive bars that wrap around the end."""
    block = max(1, int(block))
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_boot, n_blocks))
    return (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_boot, -1)[:, :n] % n


def per_period_sharpe(returns) -> float:
    r = np.asarray(returns, dtype=float)
    sd = float(r.std(ddof=1))
    return float(r.mean() / sd) if sd > 1e-12 else 0.0


def probabilistic_sharpe(returns, benchmark: float = 0.0) -> float:
    """P(true Sharpe > benchmark), allowing for skew and fat tails (benchmark per period)."""
    r = np.asarray(returns, dtype=float)
    sr = per_period_sharpe(r)
    g3 = float(skew(r))
    g4 = float(kurtosis(r, fisher=False))
    denom = 1.0 - g3 * sr + (g4 - 1.0) / 4.0 * sr * sr
    if denom <= 0.0:
        raise ValueError("Sharpe ratio variance estimate is not positive")
    return float(norm.cdf((sr - benchmark) * np.sqrt(len(r) - 1) / np.sqrt(denom)))


def expected_max_sharpe(sharpe_variance: float, n_trials: int) -> float:
    """Expected maximum Sharpe ratio of ``n_trials`` unskilled trials with this variance."""
    n_trials = int(n_trials)
    if n_trials <= 1:
        return 0.0
    z = (1.0 - EULER_GAMMA) * norm.ppf(1.0 - 1.0 / n_trials) + EULER_GAMMA * norm.ppf(
        1.0 - 1.0 / (n_trials * np.e)
    )
    return float(np.sqrt(max(sharpe_variance, 0.0)) * z)


def deflated_sharpe(returns, trial_sharpes, n_trials: int | None = None) -> dict:
    """Deflated Sharpe ratio of ``returns`` given the per-period Sharpe ratios of all trials.

    ``n_trials`` defaults to the number of trial Sharpe ratios. Pass a larger count when
    more configurations were screened than were kept.
    """
    trials = np.asarray([s for s in trial_sharpes if s is not None and np.isfinite(s)], dtype=float)
    count = len(trials) if n_trials is None else int(n_trials)
    variance = float(trials.var(ddof=1)) if len(trials) > 1 else 0.0
    sr0 = expected_max_sharpe(variance, count)
    return {
        "dsr": probabilistic_sharpe(returns, sr0),
        "sr": per_period_sharpe(returns),
        "sr0": sr0,
        "n_trials": count,
        "trial_sharpe_variance": variance,
    }


def paired_seed_test(a, b, n_boot: int = 10000, seed: int = 42, confidence: float = 0.95) -> dict:
    """Compare two systems seed by seed: ``a[i]`` and ``b[i]`` come from the same seed.

    Gives the mean and median of a - b, a percentile bootstrap interval for the mean that
    resamples seed pairs, the number of seeds on which a is higher, and the two-sided
    Wilcoxon signed-rank p-value (None when every difference is zero). Pairs with a
    missing value on either side are dropped.
    """
    if len(a) != len(b):
        raise ValueError(f"paired values need equal lengths, got {len(a)} and {len(b)}")

    def ok(v) -> bool:
        return v is not None and np.isfinite(v)

    pairs = [(float(x), float(y)) for x, y in zip(a, b) if ok(x) and ok(y)]
    diff = np.asarray([x - y for x, y in pairs], dtype=float)
    n = len(diff)
    if n == 0:
        return {"n": 0, "mean_diff": None, "median_diff": None, "ci_low": None, "ci_high": None,
                "wins": 0, "losses": 0, "wilcoxon_p": None, "confidence": confidence, "n_boot": n_boot}
    rng = np.random.default_rng(seed)
    means = diff[rng.integers(0, n, size=(int(n_boot), n))].mean(axis=1)
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    wilcoxon_p = None
    if np.any(diff != 0.0):
        from scipy.stats import wilcoxon

        wilcoxon_p = float(wilcoxon(diff, alternative="two-sided").pvalue)
    return {
        "n": n,
        "mean_diff": float(diff.mean()),
        "median_diff": float(np.median(diff)),
        "ci_low": float(low),
        "ci_high": float(high),
        "wins": int((diff > 0).sum()),
        "losses": int((diff < 0).sum()),
        "wilcoxon_p": wilcoxon_p,
        "confidence": confidence,
        "n_boot": int(n_boot),
    }


def _annual_sharpe_rows(returns: np.ndarray, periods: int) -> np.ndarray:
    sd = returns.std(axis=1, ddof=1)
    safe = np.where(sd > 1e-12, sd, 1.0)
    return np.where(sd > 1e-12, returns.mean(axis=1) / safe, 0.0) * np.sqrt(periods)


def seed_sharpe_difference(
    returns_a,
    returns_b,
    periods: int,
    n_boot: int = 2000,
    block: int | None = None,
    seed: int = 42,
    confidence: float = 0.95,
) -> dict:
    """Mean over seeds of the annualised Sharpe ratio of a minus that of b.

    ``returns_a`` and ``returns_b`` are (seeds, bars) arrays on the same bars, row i of
    each from seed i. Each bootstrap draw resamples seed pairs with replacement and the
    bars in circular blocks (the same bars for both systems), so the interval carries both
    the seed-to-seed spread and the time-series noise. The block defaults to ceil(sqrt(bars)).
    """
    a = np.asarray(returns_a, dtype=float)
    b = np.asarray(returns_b, dtype=float)
    if a.ndim != 2 or a.shape != b.shape:
        raise ValueError(f"returns need equal (seeds, bars) shapes, got {a.shape} and {b.shape}")
    n_seeds, n_bars = a.shape
    block = int(np.ceil(np.sqrt(n_bars))) if block is None else int(block)
    point = float(np.mean(_annual_sharpe_rows(a, periods) - _annual_sharpe_rows(b, periods)))
    rng = np.random.default_rng(seed)
    draws = np.empty(int(n_boot))
    for k in range(int(n_boot)):
        rows = rng.integers(0, n_seeds, size=n_seeds)
        bars = circular_block_indices(n_bars, block, 1, rng)[0]
        draws[k] = np.mean(_annual_sharpe_rows(a[rows][:, bars], periods) - _annual_sharpe_rows(b[rows][:, bars], periods))
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(draws, [tail, 100.0 - tail])
    return {
        "point": point,
        "low": float(low),
        "high": float(high),
        "share_at_or_below_zero": float(np.mean(draws <= 0.0)),
        "n_seeds": int(n_seeds),
        "n_bars": int(n_bars),
        "block": block,
        "n_boot": int(n_boot),
        "confidence": confidence,
    }


def cvar(returns, alpha: float = 0.05) -> float:
    """Conditional value at risk: the mean of the worst ``alpha`` share of returns.

    Reported as a return, so it is negative for a loss; a higher value is less risk.
    """
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must lie in (0, 1), got {alpha}")
    r = np.sort(np.asarray(returns, dtype=float))
    k = max(1, int(np.ceil(float(alpha) * len(r))))
    return float(r[:k].mean())


def block_bootstrap_difference(returns_a, returns_b, stat, n_boot: int = 2000, block: int | None = None,
                               seed: int = 42, confidence: float = 0.95) -> dict:
    """stat(a) - stat(b) with a paired circular-block bootstrap interval.

    Both series are resampled on the same bars, so the interval reflects how much the
    difference itself moves with the sample. The block defaults to ceil(sqrt(bars)).
    """
    a = np.asarray(returns_a, dtype=float)
    b = np.asarray(returns_b, dtype=float)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"need two equal-length 1-d series, got {a.shape} and {b.shape}")
    n = len(a)
    block = int(np.ceil(np.sqrt(n))) if block is None else int(block)
    rng = np.random.default_rng(seed)
    idx = circular_block_indices(n, block, int(n_boot), rng)
    draws = np.array([stat(a[i]) - stat(b[i]) for i in idx])
    tail = (1.0 - confidence) / 2.0 * 100.0
    low, high = np.percentile(draws, [tail, 100.0 - tail])
    return {
        "point": float(stat(a) - stat(b)),
        "low": float(low),
        "high": float(high),
        "share_at_or_below_zero": float(np.mean(draws <= 0.0)),
        "block": block,
        "n_boot": int(n_boot),
        "confidence": confidence,
    }


def seed_summary(values) -> dict:
    """Median and interquartile range across seeds, with mean and standard deviation beside them."""
    clean = np.asarray([v for v in values if v is not None and np.isfinite(v)], dtype=float)
    if len(clean) == 0:
        return {"n": 0, "median": None, "q25": None, "q75": None, "iqr": None, "mean": None, "std": None}
    q25, median, q75 = np.percentile(clean, [25, 50, 75])
    return {
        "n": int(len(clean)),
        "median": float(median),
        "q25": float(q25),
        "q75": float(q75),
        "iqr": float(q75 - q25),
        "mean": float(clean.mean()),
        "std": float(clean.std(ddof=1)) if len(clean) > 1 else 0.0,
    }
