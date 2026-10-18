"""The regime-structured policy: learned per-regime returns sized by a mean-variance rule."""

import numpy as np
import pandas as pd
import pytest

from crta.daily import DAILY_FEATURES
from crta.eval import strategy_returns
from crta.regime import REGIMES
from crta.structured import fit_structured, walk_forward_structured


def _frame(n=3000, seed=0, edge=0.004):
    """Regimes with a strong, known edge: bull pays +edge a bar, bear -edge; features are noise."""
    rng = np.random.default_rng(seed)
    state = np.repeat(rng.integers(0, 2, size=n // 50), 50)[:n]
    probs = np.zeros((n, len(REGIMES)))
    probs[np.arange(n), np.where(state == 0, REGIMES.index("bull"), REGIMES.index("bear"))] = 0.9
    probs += 0.1 / len(REGIMES)
    probs /= probs.sum(axis=1, keepdims=True)
    mu = np.where(state == 0, edge, -edge)
    frame = pd.DataFrame(rng.normal(0.0, 1.0, size=(n, len(DAILY_FEATURES))), columns=list(DAILY_FEATURES))
    frame["vol_20"] = 0.01
    frame["next_ret"] = rng.normal(mu, 0.01)
    frame["timestamp"] = pd.date_range("2021-01-01", periods=n, freq="4h", tz="UTC")
    for i, name in enumerate(REGIMES):
        frame[name] = probs[:, i]
    return frame


def test_the_conditioned_policy_learns_which_regime_pays():
    frame = _frame()
    policy = fit_structured(frame, include_regime=True, risk_aversion=2.0, feature_l2=1e-3)
    m = dict(zip(REGIMES, policy.regime_returns))
    assert m["bull"] > 0.0 > m["bear"]
    pos = policy.positions(frame)
    bull = frame["bull"].to_numpy() > 0.5
    assert pos[bull].mean() > 0.8 and pos[~bull].mean() < 0.2
    assert pos.min() >= 0.0 and pos.max() <= 1.0


def test_the_blind_policy_cannot_see_the_regime():
    frame = _frame()
    policy = fit_structured(frame, include_regime=False, risk_aversion=2.0, feature_l2=1e-3)
    assert policy.regime_returns is None
    predict = policy.predictor(frame)
    one_hots = np.eye(len(REGIMES))[np.arange(len(frame)) % len(REGIMES)]
    assert np.allclose(predict(one_hots), policy.positions(frame))


def test_the_predictor_reproduces_positions_on_the_actual_probabilities():
    frame = _frame()
    policy = fit_structured(frame, include_regime=True, risk_aversion=2.0, feature_l2=1e-3)
    predict = policy.predictor(frame)
    assert np.allclose(predict(frame[list(REGIMES)].to_numpy()), policy.positions(frame))


def test_fitting_is_deterministic():
    frame = _frame(seed=3)
    a = fit_structured(frame, True, 2.0, feature_l2=1e-3).positions(frame)
    b = fit_structured(frame, True, 2.0, feature_l2=1e-3).positions(frame)
    assert np.array_equal(a, b)


def test_a_large_feature_penalty_shrinks_feature_weights():
    frame = _frame(seed=4)
    loose = fit_structured(frame, True, 2.0, feature_l2=1e-6)
    tight = fit_structured(frame, True, 2.0, feature_l2=10.0)
    assert np.abs(tight.feature_weights).sum() < np.abs(loose.feature_weights).sum()


@pytest.mark.parametrize("twin", ["blind", "conditioned"])
def test_walk_forward_trades_each_fold_and_audits_only_the_conditioned_twin(twin):
    frame = _frame(n=2400)
    bounds = [(1200, 1800), (1800, 2400)]
    bars, folds = walk_forward_structured(frame, bounds, twin, 2.0, feature_l2=1e-3)
    assert len(bars) == 1200
    assert bars["position"].between(0.0, 1.0).all()
    assert np.allclose(bars["ret"], strategy_returns(bars["position"].to_numpy(), bars["next_ret"].to_numpy()))
    for fold, (start, end) in zip(folds, bounds):
        assert fold["n_train"] == start and fold["n_test"] == end - start
        assert ("v3" in fold) == (twin == "conditioned")
    if twin == "conditioned":
        assert folds[-1]["v3"]["all"] > 0.5


def test_walk_forward_rejects_a_twin_the_structured_bot_does_not_have():
    with pytest.raises(ValueError):
        walk_forward_structured(_frame(n=600), [(300, 600)], "monotone", 2.0, feature_l2=1e-3)
