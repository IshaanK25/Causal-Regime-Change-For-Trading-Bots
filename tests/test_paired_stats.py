import numpy as np
import pytest

from crta.stats import paired_seed_test, seed_sharpe_difference


def test_identical_twins_have_no_difference_and_no_test():
    a = [0.1, -0.2, 0.3, 0.0, 0.5]
    out = paired_seed_test(a, a)
    assert out["n"] == 5
    assert out["mean_diff"] == 0.0
    assert out["median_diff"] == 0.0
    assert out["ci_low"] == 0.0 and out["ci_high"] == 0.0
    assert out["wins"] == 0
    assert out["wilcoxon_p"] is None


def test_a_constant_gain_is_found_on_every_seed():
    b = np.linspace(-1.0, 1.0, 10)
    out = paired_seed_test(b + 0.5, b)
    assert out["mean_diff"] == pytest.approx(0.5)
    assert out["ci_low"] == pytest.approx(0.5) and out["ci_high"] == pytest.approx(0.5)
    assert out["wins"] == 10
    # Exact two-sided signed-rank p for 10 positive differences is 2 / 2**10.
    assert out["wilcoxon_p"] == pytest.approx(2 / 2**10)


def test_noisy_differences_give_an_interval_around_the_mean():
    rng = np.random.default_rng(3)
    b = rng.normal(0.0, 1.0, 20)
    a = b + rng.normal(0.0, 1.0, 20)
    out = paired_seed_test(a, b, n_boot=4000, seed=1)
    assert out["ci_low"] < out["mean_diff"] < out["ci_high"]
    assert 0.0 <= out["wilcoxon_p"] <= 1.0


def test_paired_test_skips_seeds_missing_on_either_side():
    out = paired_seed_test([1.0, None, 3.0, 4.0], [0.0, 1.0, np.nan, 2.0])
    assert out["n"] == 2
    assert out["mean_diff"] == pytest.approx(1.5)


def test_paired_test_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        paired_seed_test([1.0, 2.0], [1.0])


def test_sharpe_difference_is_zero_with_a_zero_interval_for_equal_returns():
    rng = np.random.default_rng(4)
    r = rng.normal(0.0005, 0.01, (6, 500))
    out = seed_sharpe_difference(r, r, periods=2190, n_boot=200, seed=0)
    assert out["point"] == 0.0
    assert out["low"] == 0.0 and out["high"] == 0.0
    assert out["n_seeds"] == 6 and out["n_bars"] == 500
    assert out["block"] == 23


def test_sharpe_difference_finds_a_strong_edge():
    rng = np.random.default_rng(5)
    noise = rng.normal(0.0, 0.01, (8, 3000))
    better = noise + 0.002
    out = seed_sharpe_difference(better, noise, periods=2190, n_boot=300, seed=0)
    assert out["point"] > 0.0
    assert out["low"] > 0.0
    assert out["low"] <= out["point"] <= out["high"]


def test_sharpe_difference_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        seed_sharpe_difference(np.zeros((3, 10)), np.zeros((3, 11)), periods=365)
