import numpy as np
import pytest

from crta.leakage import lag_rows


def test_lag_rows_hands_bar_t_the_row_from_t_minus_k():
    values = np.arange(10.0).reshape(5, 2)
    lagged = lag_rows(values, 2)
    assert lagged[2:].tolist() == values[:3].tolist()
    assert lagged[:2].tolist() == [values[0].tolist()] * 2


def test_lag_zero_is_a_copy():
    values = np.ones((3, 4))
    lagged = lag_rows(values, 0)
    assert np.array_equal(lagged, values)
    assert lagged is not values


def test_lag_must_not_be_negative():
    with pytest.raises(ValueError):
        lag_rows(np.ones((3, 1)), -1)


def test_lead_rows_hands_bar_t_the_row_from_t_plus_k():
    from crta.leakage import lead_rows

    values = np.arange(10.0).reshape(5, 2)
    led = lead_rows(values, 2)
    assert led[:3].tolist() == values[2:].tolist()
    assert led[3:].tolist() == [values[-1].tolist()] * 2
    with pytest.raises(ValueError):
        lead_rows(values, -1)


def _persistent_market(n=6000, seed=0):
    """Sticky two-state market: the state at t predicts the return into t + 1."""
    rng = np.random.default_rng(seed)
    state = np.repeat(rng.integers(0, 2, size=n // 100 + 1), 100)[:n]
    ret = rng.normal(np.where(state == 0, 0.0005, -0.0005), 0.01)
    probs = np.zeros((n, 4))
    probs[:, 0] = state == 0  # bull
    probs[:, 1] = state == 1  # bear
    next_ret = np.concatenate([ret[1:], [0.0]])
    return probs, next_ret, ret


def test_lag_audit_passes_a_causal_persistent_signal():
    from crta.leakage import lag_audit

    probs, next_ret, _ = _persistent_market()
    out = lag_audit(probs, next_ret, periods=2190, n_boot=300)
    assert not out["flagged"]
    assert out["drop"] < 0.25


def test_lag_audit_flags_a_planted_look_ahead():
    from crta.leakage import lag_audit, lead_rows

    rng = np.random.default_rng(1)
    next_ret = rng.normal(0.0, 0.01, 6000)
    # A "probability" that has seen the next return: bull when the next return is up.
    probs = np.zeros((6000, 4))
    probs[:, 0] = next_ret > 0
    probs[:, 1] = next_ret <= 0
    out = lag_audit(probs, next_ret, periods=2190, n_boot=300)
    assert out["flagged"]
    assert out["drop"] > 1.0 and out["low"] > 0.0
    assert lead_rows(probs, 0).shape == probs.shape


def _peek_k(next_ret, k):
    """Bull when the next k returns sum above zero: a signal that has seen k bars ahead."""
    padded = np.concatenate([next_ret, np.zeros(k)])
    ahead = np.array([padded[t : t + k].sum() for t in range(len(next_ret))])
    probs = np.zeros((len(next_ret), 4))
    probs[:, 0] = ahead > 0
    probs[:, 1] = ahead <= 0
    return probs


def test_delay_profile_finds_where_a_three_bar_peek_collapses():
    from crta.leakage import delay_profile, lag_audit

    rng = np.random.default_rng(3)
    next_ret = rng.normal(0.0, 0.01, 6000)
    planted = _peek_k(next_ret, 3)
    # The one-bar audit misses it: a peek delayed one bar still sees the paid return.
    assert not lag_audit(planted, next_ret, periods=2190, n_boot=200)["flagged"]
    out = delay_profile(planted, next_ret, periods=2190, max_delay=6, n_boot=200)
    assert out["flagged"]
    assert out["worst_step"] == 3
    assert len(out["sharpe"]) == 7


def test_delay_profile_passes_a_causal_persistent_signal():
    from crta.leakage import delay_profile

    probs, next_ret, _ = _persistent_market()
    out = delay_profile(probs, next_ret, periods=2190, max_delay=6, n_boot=200)
    assert not out["flagged"]
