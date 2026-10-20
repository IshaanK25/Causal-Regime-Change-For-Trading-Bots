"""Detection delay of regime labels and timing-preserving label noise."""

import numpy as np
import pytest

from crta.timing import detection_delays, relabel_noise, relabel_runs


def test_detection_delay_counts_bars_until_the_new_regime_is_named():
    states = np.array([0, 0, 0, 1, 1, 1, 1, 2, 2, 2])
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 2, 2, 2])
    out = detection_delays(labels, states)
    # The switch to 1 at bar 3 is named at bar 4; the switch to 2 at bar 7 at once.
    assert out["delays"] == [1, 0]
    assert out["detected_share"] == 1.0
    assert out["median_delay"] == 0.5


def test_a_regime_never_named_before_the_next_switch_is_undetected():
    states = np.array([0, 0, 1, 1, 0, 0])
    labels = np.array([0, 0, 0, 0, 0, 0])
    out = detection_delays(labels, states)
    assert out["delays"] == [0]
    assert out["n_switches"] == 2
    assert out["detected_share"] == 0.5


def test_relabel_noise_keeps_timing_and_hits_the_target_accuracy():
    rng = np.random.default_rng(0)
    states = np.repeat(rng.integers(0, 4, size=200), 50)
    probs = np.eye(4)[states]
    noisy = relabel_noise(probs, replace_share=0.6, seed=1)
    assert noisy.shape == probs.shape
    assert np.allclose(noisy.sum(axis=1), 1.0)
    hit = np.mean(np.argmax(noisy, axis=1) == states)
    # A replaced bar still names the right regime one time in four.
    assert hit == pytest.approx(1 - 0.6 * 0.75, abs=0.02)
    # Unchanged rows: the 40% kept plus the replaced rows that drew the true regime.
    unchanged = np.all(noisy == probs, axis=1)
    assert unchanged.mean() == pytest.approx(0.4 + 0.6 * 0.25, abs=0.02)


def test_relabel_noise_rejects_a_share_outside_zero_one():
    with pytest.raises(ValueError):
        relabel_noise(np.eye(4), replace_share=1.5)


def test_a_lucky_first_hit_does_not_count_until_the_label_settles():
    states = np.array([0] * 5 + [1] * 30)
    # Bar 1 after the switch names regime 1 by chance; the label settles from bar 6.
    labels = np.array([0] * 5 + [0, 1, 0, 0, 0, 0] + [1] * 24)
    assert detection_delays(labels, states)["delays"] == [1]
    assert detection_delays(labels, states, hold=5)["delays"] == [6]
    assert detection_delays(labels, states, hold=10)["delays"] == [6]


def test_a_regime_too_short_to_hold_the_label_is_undetected_when_settling():
    states = np.array([0] * 5 + [1] * 4 + [2] * 20)
    labels = states.copy()
    out = detection_delays(labels, states, hold=5)
    assert out["delays"] == [0]
    assert out["detected_share"] == 0.5


def test_detection_delays_rejects_a_hold_below_one():
    with pytest.raises(ValueError):
        detection_delays(np.zeros(5), np.zeros(5), hold=0)


def test_relabel_runs_replaces_whole_blocks_with_one_regime():
    rng = np.random.default_rng(0)
    states = np.repeat(rng.integers(0, 4, size=200), 50)
    probs = np.eye(4)[states]
    noisy = relabel_runs(probs, replace_share=0.6, run=42, seed=1)
    assert noisy.shape == probs.shape and np.allclose(noisy.sum(axis=1), 1.0)
    changed = ~np.all(noisy == probs, axis=1)
    named = np.argmax(noisy, axis=1)
    # Blocks of 42 bars from bar 0: the changed bars of a block all carry one regime.
    for start in range(0, len(states), 42):
        block = slice(start, start + 42)
        assert len(set(named[block][changed[block]])) <= 1
    assert changed.any()
    hit = np.mean(named == states)
    assert hit == pytest.approx(1 - 0.6 * 0.75, abs=0.05)


def test_relabel_runs_rejects_bad_settings():
    with pytest.raises(ValueError):
        relabel_runs(np.eye(4), replace_share=-0.1, run=42)
    with pytest.raises(ValueError):
        relabel_runs(np.eye(4), replace_share=0.5, run=0)
