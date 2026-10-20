"""Timing of regime labels: how late a labeller names a new regime, and noise that keeps time.

Used to separate two reasons a labeller can fail a trading agent: it names regimes late,
or it names them wrongly. ``detection_delays`` measures the first; ``relabel_noise`` and
``relabel_runs`` make the second without the first, by replacing random bars, or random
blocks of bars, of a timely input with random labels.
"""

from __future__ import annotations

import numpy as np


def detection_delays(labels, states, hold: int = 1) -> dict:
    """Bars from each true regime switch until the labels settle on the new regime.

    The label settles at the first bar from which it names the new regime for ``hold``
    bars in a row; ``hold=1`` counts the first hit, which a noisy input can score by
    chance. A switch whose regime is never settled on before the next switch is
    undetected. ``labels`` and ``states`` are integer regime indices of equal length.
    """
    labels = np.asarray(labels)
    states = np.asarray(states)
    if labels.shape != states.shape:
        raise ValueError(f"labels {labels.shape} and states {states.shape} differ in shape")
    if int(hold) < 1:
        raise ValueError(f"hold must be at least one bar, got {hold}")
    hold = int(hold)
    switches = np.flatnonzero(states[1:] != states[:-1]) + 1
    ends = np.append(switches[1:], len(states))
    delays = []
    for start, end in zip(switches, ends):
        named = (labels[start:end] == states[start]).astype(int)
        if len(named) < hold:
            continue
        held = np.flatnonzero(np.convolve(named, np.ones(hold, dtype=int), mode="valid") == hold)
        if len(held):
            delays.append(int(held[0]))
    n = len(switches)
    return {
        "delays": delays,
        "n_switches": int(n),
        "detected_share": float(len(delays) / n) if n else None,
        "median_delay": float(np.median(delays)) if delays else None,
    }


def relabel_noise(probs, replace_share: float, seed: int = 0) -> np.ndarray:
    """Replace each bar, with probability ``replace_share``, by a one-hot of a random regime.

    The kept bars are untouched, so the input stays on time while its accuracy falls.
    """
    if not 0.0 <= float(replace_share) <= 1.0:
        raise ValueError(f"replace_share must lie in [0, 1], got {replace_share}")
    probs = np.asarray(probs, dtype=float)
    rng = np.random.default_rng(seed)
    out = probs.copy()
    replace = rng.random(len(probs)) < float(replace_share)
    out[replace] = np.eye(probs.shape[1])[rng.integers(0, probs.shape[1], size=int(replace.sum()))]
    return out


def relabel_runs(probs, replace_share: float, run: int, seed: int = 0) -> np.ndarray:
    """Replace whole blocks of ``run`` bars, each with probability ``replace_share``, by one random regime.

    Blocks start at bar 0. Unlike ``relabel_noise``, an error persists for a block, as a
    real labeller's mistakes do, so it adds no bar-to-bar churn.
    """
    if not 0.0 <= float(replace_share) <= 1.0:
        raise ValueError(f"replace_share must lie in [0, 1], got {replace_share}")
    if int(run) < 1:
        raise ValueError(f"run must be at least one bar, got {run}")
    probs = np.asarray(probs, dtype=float)
    rng = np.random.default_rng(seed)
    block = np.arange(len(probs)) // int(run)
    n_blocks = int(block[-1]) + 1 if len(probs) else 0
    replace = (rng.random(n_blocks) < float(replace_share))[block]
    regime = rng.integers(0, probs.shape[1], size=n_blocks)[block]
    out = probs.copy()
    out[replace] = np.eye(probs.shape[1])[regime[replace]]
    return out
