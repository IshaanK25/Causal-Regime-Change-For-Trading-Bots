"""Timing of regime labels: how late a labeller names a new regime, and noise that keeps time.

Used to separate two reasons a labeller can fail a trading agent: it names regimes late,
or it names them wrongly. ``detection_delays`` measures the first; ``relabel_noise`` makes
the second without the first, by replacing random bars of a timely input with random labels.
"""

from __future__ import annotations

import numpy as np


def detection_delays(labels, states) -> dict:
    """Bars from each true regime switch until the labels first name the new regime.

    A switch whose regime is never named before the next switch is undetected. ``labels``
    and ``states`` are integer regime indices of equal length.
    """
    labels = np.asarray(labels)
    states = np.asarray(states)
    if labels.shape != states.shape:
        raise ValueError(f"labels {labels.shape} and states {states.shape} differ in shape")
    switches = np.flatnonzero(states[1:] != states[:-1]) + 1
    ends = np.append(switches[1:], len(states))
    delays = []
    for start, end in zip(switches, ends):
        hits = np.flatnonzero(labels[start:end] == states[start])
        if len(hits):
            delays.append(int(hits[0]))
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
