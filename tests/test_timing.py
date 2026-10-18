"""Detection delay of regime labels and timing-preserving label noise."""

import numpy as np
import pytest

from crta.timing import detection_delays, relabel_noise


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
