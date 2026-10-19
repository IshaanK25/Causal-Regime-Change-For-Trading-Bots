"""PPO trains every head end to end, and a saved monotone twin reloads with its constraint."""

import numpy as np
import pandas as pd
import pytest
import torch as th
from stable_baselines3 import PPO

from crta.agent import load_twin
from crta.daily import DAILY_FEATURES, Scaler, audit_predictor, daily_frame, run_positions, train_daily, walk_forward_cell
from crta.eval import strategy_returns


def _daily(days=200, seed=1):
    rng = np.random.default_rng(seed)
    n = days * 6
    close = 100 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, n)))
    frame = pd.DataFrame(
        {
            "timestamp": pd.date_range("2021-01-01", periods=n, freq="4h", tz="UTC"),
            "open": close,
            "high": close,
            "low": close,
            "close": close,
            "volume": 1.0,
        }
    )
    return daily_frame(frame, rng.dirichlet(np.ones(4), size=n))


@pytest.mark.parametrize("head", ["beta", "tanh01", "clip01"])
@pytest.mark.parametrize("monotone", [False, True])
def test_every_head_trains_and_trades_inside_zero_one(head, monotone):
    daily = _daily()
    scaler = Scaler.fit(daily[list(DAILY_FEATURES)].to_numpy())
    model = train_daily(daily, True, head, 2.0, seed=0, timesteps=512, scaler=scaler, monotone=monotone, regime_rank=[1, 3, 0, 2])
    pos = run_positions(model, daily, True, head, scaler)
    assert len(pos) == len(daily)
    assert pos.min() >= 0.0 and pos.max() <= 1.0


def test_audit_predictor_matches_the_rollout_on_the_actual_probabilities():
    daily = _daily()
    scaler = Scaler.fit(daily[list(DAILY_FEATURES)].to_numpy())
    model = train_daily(daily, True, "beta", 2.0, seed=0, timesteps=512, scaler=scaler)
    pos = run_positions(model, daily, True, "beta", scaler)
    before = np.concatenate([[0.0], pos[:-1]])
    predict = audit_predictor(model, daily, before, scaler)
    probs = daily[["bull", "bear", "calm", "crisis"]].to_numpy()
    assert np.allclose(predict(probs), pos, atol=1e-5)


def test_a_saved_monotone_twin_reloads_with_its_rank(tmp_path):
    daily = _daily()
    scaler = Scaler.fit(daily[list(DAILY_FEATURES)].to_numpy())
    model = train_daily(daily, True, "beta", 2.0, seed=0, timesteps=256, scaler=scaler, monotone=True, regime_rank=[1, 3, 0, 2])
    model.save(tmp_path / "twin")
    loaded = PPO.load(tmp_path / "twin", device="cpu")
    assert loaded.policy.monotone and loaded.policy.regime_rank == [1, 3, 0, 2]
    obs = th.randn(16, len(DAILY_FEATURES) + 1 + 4)
    assert th.allclose(loaded.policy.position(obs), model.policy.position(obs), atol=1e-6)


@pytest.mark.parametrize("twin", ["blind", "conditioned", "monotone"])
def test_walk_forward_cell_trades_each_fold_and_audits_only_regime_twins(twin):
    daily = _daily()
    bounds = [(80, 140), (140, len(daily))]
    bars, folds = walk_forward_cell(daily, bounds, twin, "beta", 2.0, seed=0, passes=1, min_timesteps=256)
    assert len(bars) == len(daily) - 80
    assert [f["fold"] for f in folds] == [0, 1]
    assert bars["position"].between(0.0, 1.0).all()
    assert np.allclose(bars["ret"], strategy_returns(bars["position"].to_numpy(), bars["next_ret"].to_numpy()))
    for fold, (start, end) in zip(folds, bounds):
        assert fold["n_train"] == start and fold["n_test"] == end - start
        assert ("v3" in fold) == (twin != "blind")
        if twin != "blind":
            assert fold["v3"]["n"] == end - start


def test_walk_forward_cell_saves_each_fold_model_and_it_replays_the_fold(tmp_path):
    daily = _daily()
    bounds = [(80, 140), (140, len(daily))]
    bars, _ = walk_forward_cell(daily, bounds, "conditioned", "beta", 2.0, seed=0, passes=1, min_timesteps=256, model_dir=tmp_path)
    for fold, (start, end) in enumerate(bounds):
        model, meta = load_twin(tmp_path / f"fold{fold}.zip")
        assert (meta["fold"], meta["twin"], meta["head"], meta["n_train"]) == (fold, "conditioned", "beta", start)
        scaler = Scaler(mean=np.array(meta["scaler_mean"]), std=np.array(meta["scaler_std"]))
        test = daily.iloc[start:end].reset_index(drop=True)
        pos = run_positions(model, test, True, "beta", scaler, start=meta["start_position"])
        assert np.array_equal(pos, bars.loc[bars["fold"] == fold, "position"].to_numpy())


def test_walk_forward_cell_saves_nothing_without_a_model_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    walk_forward_cell(_daily(), [(80, 140)], "blind", "beta", 2.0, seed=0, passes=1, min_timesteps=256)
    assert list(tmp_path.iterdir()) == []


def test_walk_forward_cell_rejects_an_unknown_twin():
    with pytest.raises(ValueError):
        walk_forward_cell(_daily(), [(80, 140)], "oracle", "beta", 2.0, seed=0)


def test_train_daily_keeps_the_study_discount_unless_told_otherwise():
    daily = _daily()
    scaler = Scaler.fit(daily[list(DAILY_FEATURES)].to_numpy())
    default = train_daily(daily, True, "beta", 2.0, seed=0, timesteps=256, scaler=scaler)
    myopic = train_daily(daily, True, "beta", 2.0, seed=0, timesteps=256, scaler=scaler, gamma=0.0)
    assert default.gamma == 0.99
    assert myopic.gamma == 0.0


def test_walk_forward_cell_passes_ppo_settings_to_the_trainer(monkeypatch):
    import crta.daily as daily_mod

    seen = []
    real = daily_mod.train_daily

    def spy(*args, **kwargs):
        seen.append(kwargs.get("gamma"))
        return real(*args, **kwargs)

    monkeypatch.setattr(daily_mod, "train_daily", spy)
    walk_forward_cell(_daily(), [(80, 140)], "conditioned", "beta", 2.0, seed=0, passes=1, min_timesteps=256, ppo_kwargs={"gamma": 0.5})
    assert seen == [0.5]
