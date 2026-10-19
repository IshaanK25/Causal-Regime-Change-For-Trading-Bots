import numpy as np
import pandas as pd
import pytest

from crta.data import model_frame
from crta.regime import REGIMES
from crta.synthetic import DEFAULT_MARKET, RegimeMarket, filtered_probs, simulate_market, transition_matrix


def test_transition_matrix_rows_sum_to_one_and_stay_on_the_diagonal():
    P = transition_matrix((100.0, 50.0, 100.0, 20.0))
    assert P.shape == (4, 4)
    assert np.allclose(P.sum(axis=1), 1.0)
    assert np.allclose(np.diag(P), [0.99, 0.98, 0.99, 0.95])
    assert np.allclose(transition_matrix(100.0, 4), transition_matrix((100.0,) * 4))


def test_market_spec_rejects_bad_parameters():
    with pytest.raises(ValueError):
        RegimeMarket(mu=(0.0, 0.0, 0.0), sigma=(0.01,) * 4, duration=(100.0,) * 4)
    with pytest.raises(ValueError):
        RegimeMarket(mu=(0.0,) * 4, sigma=(0.01, 0.0, 0.01, 0.01), duration=(100.0,) * 4)
    with pytest.raises(ValueError):
        RegimeMarket(mu=(0.0,) * 4, sigma=(0.01,) * 4, duration=(100.0, 1.0, 100.0, 100.0))


def test_simulation_is_reproducible_and_returns_follow_the_states():
    ohlcv, states = simulate_market(4000, DEFAULT_MARKET, seed=3)
    again, states_again = simulate_market(4000, DEFAULT_MARKET, seed=3)
    assert ohlcv.equals(again) and np.array_equal(states, states_again)
    assert list(ohlcv.columns) == ["timestamp", "open", "high", "low", "close", "volume"]
    assert (ohlcv["high"] >= ohlcv[["open", "close"]].max(axis=1)).all()
    assert (ohlcv["low"] <= ohlcv[["open", "close"]].min(axis=1)).all()
    log_ret = np.diff(np.log(ohlcv["close"].to_numpy()))
    crisis = states[1:] == REGIMES.index("crisis")
    calm = states[1:] == REGIMES.index("calm")
    assert log_ret[crisis].std() > 2 * log_ret[calm].std()


def test_regimes_persist_for_about_the_expected_duration():
    _ohlcv, states = simulate_market(20000, DEFAULT_MARKET, seed=1)
    switches = np.count_nonzero(np.diff(states))
    expected = 20000 * len(REGIMES) / sum(DEFAULT_MARKET.duration)
    assert 0.6 * expected < switches < 1.4 * expected
    # One path has only ~135 regime visits; time shares need a much longer one.
    _ohlcv, long_states = simulate_market(200000, DEFAULT_MARKET, seed=1)
    share = np.bincount(long_states, minlength=4) / len(long_states)
    assert np.allclose(share, DEFAULT_MARKET.share, atol=0.03)


def test_filtered_probabilities_are_causal_and_informative():
    ohlcv, states = simulate_market(5000, DEFAULT_MARKET, seed=2)
    log_ret = np.diff(np.log(ohlcv["close"].to_numpy()), prepend=np.nan)
    probs = filtered_probs(log_ret, DEFAULT_MARKET)
    assert probs.shape == (5000, 4)
    assert np.allclose(probs.sum(axis=1), 1.0)
    # Changing later returns must not change earlier probabilities.
    scrambled = log_ret.copy()
    scrambled[3000:] = np.random.default_rng(0).permutation(scrambled[3000:])
    assert np.allclose(filtered_probs(scrambled, DEFAULT_MARKET)[:3000], probs[:3000])
    hit = np.mean(np.argmax(probs[100:], axis=1) == states[100:])
    assert hit > 0.6


def test_simulated_candles_build_the_model_frame():
    ohlcv, _states = simulate_market(600, DEFAULT_MARKET, seed=4)
    frame = model_frame(ohlcv)
    assert len(frame) > 500
    assert frame["timestamp"].iloc[0] > pd.Timestamp("2021-01-01", tz="UTC")


def test_window_smoothing_matches_the_filter_at_each_window_end_only():
    from crta.synthetic import window_smoothed_probs

    ohlcv, _states = simulate_market(600, DEFAULT_MARKET, seed=5)
    log_ret = np.diff(np.log(ohlcv["close"].to_numpy()), prepend=np.nan)
    filtered = filtered_probs(log_ret, DEFAULT_MARKET)
    smoothed = window_smoothed_probs(log_ret, DEFAULT_MARKET, window=42)
    assert smoothed.shape == filtered.shape
    assert np.allclose(smoothed.sum(axis=1), 1.0)
    ends = np.arange(41, 600, 42)
    assert np.allclose(smoothed[ends], filtered[ends])
    assert not np.allclose(smoothed, filtered)
    # Bar t of a window uses later bars of the same window, never bars past its end.
    changed = log_ret.copy()
    changed[84:] = 0.0
    assert np.allclose(window_smoothed_probs(changed, DEFAULT_MARKET, window=42)[:84], smoothed[:84])
