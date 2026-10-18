"""Helpers for the lag test: a signal that looks ahead loses its edge when delayed."""

from __future__ import annotations

import numpy as np


def lag_rows(values, bars: int = 1) -> np.ndarray:
    """Row t gets row t - bars. The first rows repeat row 0, the earliest value known."""
    if int(bars) < 0:
        raise ValueError(f"lag must be non-negative, got {bars}")
    values = np.asarray(values, dtype=float)
    out = values.copy()
    bars = int(bars)
    if bars == 0 or len(values) == 0:
        return out
    out[bars:] = values[:-bars]
    out[:bars] = values[0]
    return out


# A one-bar delay that costs the hand rule more than this much annualised Sharpe, with a
# 95% block-bootstrap interval of the cost above zero, is flagged as look-ahead. Regimes
# last tens to hundreds of bars, so a legitimate signal loses little to one bar of delay.
LEAK_DROP = 0.25


def lead_rows(values, bars: int = 1) -> np.ndarray:
    """Row t gets row t + bars: a planted look-ahead. The last rows repeat the final row."""
    if int(bars) < 0:
        raise ValueError(f"lead must be non-negative, got {bars}")
    values = np.asarray(values, dtype=float)
    out = values.copy()
    bars = int(bars)
    if bars == 0 or len(values) == 0:
        return out
    out[:-bars] = values[bars:]
    out[-bars:] = values[-1]
    return out


def lag_audit(probs, next_ret, periods: int, n_boot: int = 2000, seed: int = 42, threshold: float = LEAK_DROP) -> dict:
    """The hand rule 1 - p(bear) - p(crisis) on ``probs`` and on ``probs`` delayed one bar.

    Returns both annualised Sharpe ratios, the drop with its block-bootstrap interval (the
    same bars resampled for both), and whether the input is flagged as look-ahead.
    """
    from crta.baselines import regime_rule_position
    from crta.eval import strategy_returns
    from crta.stats import seed_sharpe_difference

    probs = np.asarray(probs, dtype=float)
    next_ret = np.asarray(next_ret, dtype=float)
    now = strategy_returns(regime_rule_position(probs), next_ret)
    delayed = strategy_returns(regime_rule_position(lag_rows(probs, 1)), next_ret)
    gap = seed_sharpe_difference(now[None, :], delayed[None, :], periods=periods, n_boot=n_boot, seed=seed)

    def sharpe(r: np.ndarray) -> float:
        sd = r.std(ddof=1)
        return float(r.mean() / sd * np.sqrt(periods)) if sd > 1e-12 else 0.0

    return {
        "sharpe": sharpe(now),
        "sharpe_delayed": sharpe(delayed),
        "drop": gap["point"],
        "low": gap["low"],
        "high": gap["high"],
        "flagged": bool(gap["point"] > threshold and gap["low"] > 0.0),
        "threshold": threshold,
    }


def delay_profile(
    probs,
    next_ret,
    periods: int,
    max_delay: int = 10,
    n_boot: int = 2000,
    seed: int = 42,
    threshold: float = LEAK_DROP,
) -> dict:
    """The hand rule's Sharpe ratio with the input delayed by 0, 1, ..., ``max_delay`` bars.

    A signal that has seen k bars ahead keeps its edge while the delay is under k and
    loses it at delay k, so the profile has a cliff where the one-bar audit sees nothing.
    Each step d -> d + 1 gets the same rule as lag_audit; the input is flagged when any
    step is a cliff, and ``worst_step`` is the delay at which the largest cliff lands.
    """
    from crta.baselines import regime_rule_position
    from crta.eval import strategy_returns
    from crta.stats import seed_sharpe_difference

    probs = np.asarray(probs, dtype=float)
    next_ret = np.asarray(next_ret, dtype=float)
    returns = [strategy_returns(regime_rule_position(lag_rows(probs, d)), next_ret) for d in range(int(max_delay) + 1)]

    def sharpe(r: np.ndarray) -> float:
        sd = r.std(ddof=1)
        return float(r.mean() / sd * np.sqrt(periods)) if sd > 1e-12 else 0.0

    steps = []
    for d in range(int(max_delay)):
        gap = seed_sharpe_difference(returns[d][None, :], returns[d + 1][None, :], periods=periods, n_boot=n_boot, seed=seed)
        steps.append({"to_delay": d + 1, "drop": gap["point"], "low": gap["low"], "high": gap["high"],
                      "cliff": bool(gap["point"] > threshold and gap["low"] > 0.0)})
    worst = max(steps, key=lambda s: s["drop"])
    return {
        "sharpe": [sharpe(r) for r in returns],
        "steps": steps,
        "worst_step": int(worst["to_delay"]),
        "worst_drop": float(worst["drop"]),
        "flagged": any(s["cliff"] for s in steps),
        "threshold": threshold,
    }
