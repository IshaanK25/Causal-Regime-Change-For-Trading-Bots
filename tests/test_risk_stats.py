"""Downside risk: CVaR, and paired block-bootstrap intervals for any statistic."""

import numpy as np
import pytest

from crta.stats import block_bootstrap_difference, cvar


def test_cvar_is_the_mean_of_the_worst_tail():
    r = np.arange(-10.0, 10.0)  # 20 returns
    assert cvar(r, alpha=0.1) == pytest.approx(-9.5)  # worst two: -10 and -9
    assert cvar(r, alpha=0.05) == pytest.approx(-10.0)


def test_cvar_rejects_a_tail_outside_zero_one():
    with pytest.raises(ValueError):
        cvar([1.0, 2.0], alpha=0.0)
    with pytest.raises(ValueError):
        cvar([1.0, 2.0], alpha=1.5)


def test_identical_strategies_have_a_zero_difference_interval():
    rng = np.random.default_rng(0)
    r = rng.normal(0.0, 0.01, 800)
    out = block_bootstrap_difference(r, r, lambda x: cvar(x, 0.05), n_boot=200, seed=0)
    assert out["point"] == 0.0 and out["low"] == 0.0 and out["high"] == 0.0
    assert out["block"] == 29


def test_a_shifted_strategy_shows_its_shift():
    rng = np.random.default_rng(1)
    b = rng.normal(0.0, 0.01, 2000)
    a = b + 0.002
    out = block_bootstrap_difference(a, b, np.mean, n_boot=300, seed=0)
    assert out["point"] == pytest.approx(0.002)
    assert out["low"] == pytest.approx(0.002) and out["high"] == pytest.approx(0.002)


def test_a_safer_strategy_has_a_positive_cvar_difference():
    rng = np.random.default_rng(2)
    b = rng.standard_t(3, 3000) * 0.01
    a = np.where(b < -0.02, 0.0, b)  # sits out the worst bars
    out = block_bootstrap_difference(a, b, lambda x: cvar(x, 0.05), n_boot=300, seed=0)
    assert out["point"] > 0.0 and out["low"] > 0.0
    assert out["share_at_or_below_zero"] == 0.0


def test_difference_rejects_unequal_lengths():
    with pytest.raises(ValueError):
        block_bootstrap_difference(np.zeros(10), np.zeros(11), np.mean)
