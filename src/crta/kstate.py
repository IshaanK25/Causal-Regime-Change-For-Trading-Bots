"""A K-state walk-forward HMM labeller, for checking that results do not hinge on four regimes.

The named trackers are built for exactly four regimes. The structured agent needs no names:
it learns one expected return per state. This labeller refits a K-state Gaussian HMM every
``stride`` bars on the rows before the window and filters the window causally, after running
the filter over the ``warm`` rows before it. States are sorted by the mean of the first
feature (the log return) at every refit, so state i is the i-th lowest-return state in every
window and keeps a stable meaning across refits.
"""

from __future__ import annotations

import numpy as np
from hmmlearn.hmm import GaussianHMM

from crta.regime import BURN, STRIDE, RegimeModel, forward_filter

WARM = 252


def _fit(X: np.ndarray, k: int, seed: int) -> RegimeModel:
    mu = X.mean(axis=0)
    sd = np.where(X.std(axis=0) < 1e-8, 1.0, X.std(axis=0))
    model = GaussianHMM(n_components=int(k), covariance_type="diag", n_iter=200, random_state=seed, min_covar=1e-3)
    model.fit((X - mu) / sd)
    trans = np.array(model.transmat_, dtype=float, copy=True)
    dead = trans.sum(axis=1) < 1e-8
    if np.any(dead):
        trans[dead] = 1.0 / trans.shape[1]
        model.transmat_ = trans
    if np.asarray(model.startprob_).sum() < 1e-8:
        model.startprob_ = np.full(int(k), 1.0 / int(k))
    return RegimeModel(hmm=model, mapping={}, mu=mu, sd=sd)


def track_k(X, k: int, burn: int = BURN, stride: int = STRIDE, seed: int = 42, warm: int = WARM) -> np.ndarray:
    """(rows, k) filtered state probabilities; column i is the i-th lowest-return state."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    if int(k) < 2:
        raise ValueError(f"need at least two states, got {k}")
    if n < max(int(burn), int(k) * 5):
        raise ValueError(f"need at least {max(int(burn), int(k) * 5)} rows, got {n}")
    out = np.empty((n, int(k)))

    def filtered(model: RegimeModel, start: int, end: int) -> np.ndarray:
        lead = max(0, start - int(warm))
        proba = forward_filter(model, X[lead:end])[start - lead :]
        order = np.argsort(np.asarray(model.hmm.means_)[:, 0] * model.sd[0] + model.mu[0])
        return proba[:, order]

    model = _fit(X[:burn], k, seed)
    out[:burn] = filtered(model, 0, burn)
    for start in range(int(burn), n, int(stride)):
        end = min(start + int(stride), n)
        model = _fit(X[:start], k, seed)
        out[start:end] = filtered(model, start, end)
    return out
