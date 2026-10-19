"""Parts of the sensitivity study: a cost setting, K-state inputs, and a K-state labeller."""

import numpy as np
import pandas as pd
import pytest

from crta.daily import DAILY_FEATURES
from crta.eval import TURNOVER_COST, strategy_returns
from crta.kstate import track_k
from crta.structured import fit_structured, walk_forward_structured


def test_strategy_returns_takes_a_cost_and_keeps_the_default():
    pos = np.array([0.0, 1.0, 1.0, 0.0])
    nxt = np.array([0.01, 0.02, -0.01, 0.03])
    assert np.allclose(strategy_returns(pos, nxt), strategy_returns(pos, nxt, cost=TURNOVER_COST))
    free = strategy_returns(pos, nxt, cost=0.0)
    assert np.allclose(free, pos * nxt)
    dear = strategy_returns(pos, nxt, cost=0.01)
    assert dear.sum() < free.sum()


def _frame(n=2400, k=3, seed=0, edge=0.004):
    rng = np.random.default_rng(seed)
    state = np.repeat(rng.integers(0, k, size=n // 60 + 1), 60)[:n]
    probs = np.full((n, k), 0.1 / k)
    probs[np.arange(n), state] += 0.9
    mu = np.linspace(-edge, edge, k)[state]
    frame = pd.DataFrame(rng.normal(0.0, 1.0, size=(n, len(DAILY_FEATURES))), columns=list(DAILY_FEATURES))
    frame["vol_20"] = 0.01
    frame["next_ret"] = rng.normal(mu, 0.01)
    frame["timestamp"] = pd.date_range("2021-01-01", periods=n, freq="4h", tz="UTC")
    cols = tuple(f"s{i}" for i in range(k))
    for i, c in enumerate(cols):
        frame[c] = probs[:, i]
    return frame, cols, state


def test_the_structured_bot_learns_from_k_state_columns():
    frame, cols, state = _frame(k=3)
    policy = fit_structured(frame, True, 2.0, feature_l2=1e-3, prob_cols=cols)
    assert policy.regime_returns.shape == (3,)
    assert policy.regime_returns[2] > 0.0 > policy.regime_returns[0]
    pos = policy.positions(frame)
    assert pos[state == 2].mean() > 0.8 and pos[state == 0].mean() < 0.2


def test_a_higher_cost_trades_less():
    frame, cols, _ = _frame(k=3, edge=0.0008)
    cheap = fit_structured(frame, True, 2.0, feature_l2=1e-3, prob_cols=cols, cost=0.0).positions(frame)
    dear = fit_structured(frame, True, 2.0, feature_l2=1e-3, prob_cols=cols, cost=0.01).positions(frame)
    assert np.abs(np.diff(dear)).sum() <= np.abs(np.diff(cheap)).sum()


def test_walk_forward_with_k_states_skips_the_named_regime_audit():
    frame, cols, _ = _frame(k=5)
    bars, folds = walk_forward_structured(frame, [(1200, 1800), (1800, 2400)], "conditioned", 2.0, 1e-3, prob_cols=cols, cost=0.0)
    assert len(bars) == 1200
    assert all("v3" not in f for f in folds)
    assert np.allclose(bars["ret"], strategy_returns(bars["position"].to_numpy(), bars["next_ret"].to_numpy(), cost=0.0))


def _two_regime_features(n=1800, seed=1):
    rng = np.random.default_rng(seed)
    state = np.repeat(rng.integers(0, 2, size=n // 100 + 1), 100)[:n]
    ret = rng.normal(np.where(state == 0, -0.01, 0.01), 0.004)
    vol = np.where(state == 0, 0.02, 0.005) + rng.normal(0, 0.001, n)
    return np.column_stack([ret, vol, rng.normal(0, 1, n)]), state


@pytest.mark.parametrize("k", [2, 3])
def test_track_k_gives_filtered_probabilities_sorted_by_mean_return(k):
    X, state = _two_regime_features()
    probs = track_k(X, k, burn=300, stride=150, seed=0)
    assert probs.shape == (len(X), k)
    assert np.allclose(probs.sum(axis=1), 1.0)
    late = slice(300, None)
    # State 0 has the lowest mean return, so it should dominate the down regime.
    down = state[late] == 0
    assert probs[late][down, 0].mean() > probs[late][~down, 0].mean()


def test_track_k_is_causal():
    X, _ = _two_regime_features()
    probs = track_k(X, 2, burn=300, stride=150, seed=0)
    scrambled = X.copy()
    scrambled[1200:] = np.random.default_rng(5).permutation(scrambled[1200:])
    again = track_k(scrambled, 2, burn=300, stride=150, seed=0)
    assert np.allclose(again[:1200], probs[:1200])
