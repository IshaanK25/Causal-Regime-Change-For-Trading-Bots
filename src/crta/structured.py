"""Regime-structured policy: a mean-variance position on a learned expected return.

    blind twin        E_t = b + w . x_t
    conditioned twin  E_t = p_t . m + w . x_t
    position          a_t = clip(E_t / (2 lambda s_t^2), 0, 1)

x_t are the scaled market features, p_t the regime probabilities, m one learned return
per regime (which also plays the intercept, since p sums to one) and s_t the 20-bar
volatility. The twins differ only in the regime block.

All weights are trained by gradient ascent on the trading reward
a r - c |a - a_prev| - lambda a^2 s^2, as in direct reinforcement (Moody and Saffell,
2001): r does not depend on the action, so the reward is differentiable in a. The clip
passes gradients straight through, so a policy sitting at a limit can still move. The last
20% of the training rows are a validation slice for early stopping, the feature weights
carry an L2 penalty, and training is full-batch and deterministic.

Why this shape: on the synthetic market a general network over the same inputs, trained
by PPO or by direct reinforcement, learns noise or settles at a limit, while the edge is a
small per-regime mean next to large noise. Fixing the form of the policy to "estimate the
regime's return, then size it" leaves only a handful of weights to learn.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from crta.daily import DAILY_FEATURES, LONG_FLAT_DELTAS, Scaler
from crta.eval import TURNOVER_COST, strategy_returns
from crta.regime import REGIMES
from crta.verify import audit_many_v3, empirical_banks, regime_order, verifier_report

STRUCTURED_TWINS = ("blind", "conditioned")
BPS = 1e-4  # weights are learned in basis points of return
VAL_SHARE = 0.2
EPOCHS = 800
LEARNING_RATE = 0.05  # basis points per Adam step
REWARD_SCALE = 100.0
VOL_FLOOR = 1e-6


def _size(expected: np.ndarray, vol: np.ndarray, risk_aversion: float) -> np.ndarray:
    s2 = np.maximum(np.asarray(vol, dtype=float), VOL_FLOOR) ** 2
    return np.clip(np.asarray(expected, dtype=float) / (2.0 * risk_aversion * s2), 0.0, 1.0)


@dataclass(frozen=True)
class StructuredPolicy:
    """Fitted weights, in return units, and the feature scaler of the training fold."""

    scaler: Scaler
    risk_aversion: float
    feature_weights: np.ndarray
    intercept: float
    regime_returns: np.ndarray | None
    prob_cols: tuple[str, ...] = REGIMES

    def _feature_part(self, frame: pd.DataFrame) -> np.ndarray:
        return self.scaler.transform(frame[list(DAILY_FEATURES)].to_numpy(dtype=float)) @ self.feature_weights

    def expected(self, frame: pd.DataFrame, probs=None) -> np.ndarray:
        base = self._feature_part(frame)
        if self.regime_returns is None:
            return base + self.intercept
        p = frame[list(self.prob_cols)].to_numpy(dtype=float) if probs is None else np.asarray(probs, dtype=float)
        return base + p @ self.regime_returns

    def positions(self, frame: pd.DataFrame) -> np.ndarray:
        return _size(self.expected(frame), frame["vol_20"].to_numpy(dtype=float), self.risk_aversion)

    def predictor(self, frame: pd.DataFrame):
        """predict(prob rows) -> positions, holding each bar's features and volatility fixed."""
        feature_part = self._feature_part(frame)
        vol = frame["vol_20"].to_numpy(dtype=float)
        n = len(frame)

        def predict(batch) -> np.ndarray:
            batch = np.asarray(batch, dtype=float)
            idx = np.arange(len(batch)) % n
            if self.regime_returns is None:
                expected = feature_part[idx] + self.intercept
            else:
                expected = feature_part[idx] + batch @ self.regime_returns
            return _size(expected, vol[idx], self.risk_aversion)

        return predict


def fit_structured(
    frame: pd.DataFrame,
    include_regime: bool,
    risk_aversion: float,
    feature_l2: float,
    val_share: float = VAL_SHARE,
    epochs: int = EPOCHS,
    learning_rate: float = LEARNING_RATE,
    prob_cols: tuple[str, ...] = REGIMES,
    cost: float = TURNOVER_COST,
) -> StructuredPolicy:
    """Fit one twin on ``frame`` (training rows only) by gradient ascent on the reward.

    ``prob_cols`` names the probability columns (the four named regimes by default, or any
    K states); ``cost`` is the turnover cost charged per unit traded.
    """
    import torch as th

    th.set_num_threads(1)
    scaler = Scaler.fit(frame[list(DAILY_FEATURES)].to_numpy(dtype=float))

    def t(a) -> th.Tensor:
        return th.as_tensor(np.array(a, dtype=np.float64))

    x = t(scaler.transform(frame[list(DAILY_FEATURES)].to_numpy(dtype=float)))
    p = t(frame[list(prob_cols)].to_numpy(dtype=float))
    r = t(frame["next_ret"].to_numpy(dtype=float))
    s2 = t(np.maximum(frame["vol_20"].to_numpy(dtype=float), VOL_FLOOR) ** 2)
    cut = int(round(len(frame) * (1.0 - val_share)))
    if cut < 2 or len(frame) - cut < 2:
        raise ValueError(f"need at least two training and two validation rows, got {len(frame)} rows")
    start_bps = float(r[:cut].mean()) / BPS
    w = th.zeros(x.shape[1], dtype=th.float64, requires_grad=True)
    level = th.full((len(prob_cols) if include_regime else 1,), start_bps, dtype=th.float64, requires_grad=True)

    def objective(rows: slice) -> th.Tensor:
        e = (x[rows] @ w + (p[rows] @ level if include_regime else level[0])) * BPS
        z = e / (2.0 * risk_aversion * s2[rows])
        a = z + (th.clamp(z, 0.0, 1.0) - z).detach()
        reward = (a * r[rows] - risk_aversion * a * a * s2[rows]).sum() - float(cost) * th.abs(a[1:] - a[:-1]).sum()
        return REWARD_SCALE * reward / len(a)

    train, val = slice(0, cut), slice(cut, len(frame))
    opt = th.optim.Adam([w, level], lr=learning_rate)
    with th.no_grad():
        best = float(objective(val))
    best_w, best_level = w.detach().clone(), level.detach().clone()
    for _ in range(int(epochs)):
        opt.zero_grad()
        loss = -objective(train) + feature_l2 * (w * w).sum()
        loss.backward()
        opt.step()
        with th.no_grad():
            score = float(objective(val))
        if score > best:
            best, best_w, best_level = score, w.detach().clone(), level.detach().clone()
    level_ret = best_level.numpy() * BPS
    return StructuredPolicy(
        scaler=scaler,
        risk_aversion=float(risk_aversion),
        feature_weights=best_w.numpy() * BPS,
        intercept=0.0 if include_regime else float(level_ret[0]),
        regime_returns=level_ret if include_regime else None,
        prob_cols=tuple(prob_cols),
    )


def walk_forward_structured(
    frame: pd.DataFrame,
    bounds: list[tuple[int, int]],
    twin: str,
    risk_aversion: float,
    feature_l2: float,
    deltas: dict | None = None,
    prob_cols: tuple[str, ...] = REGIMES,
    cost: float = TURNOVER_COST,
) -> tuple[pd.DataFrame, list[dict]]:
    """Fit one twin per fold on the rows before it, trade the fold, audit the conditioned twin.

    The same contract as crta.daily.walk_forward_cell, so the studies can swap agents. With
    unnamed K-state columns there is no defensive order, so the verifier audit is skipped.
    """
    if twin not in STRUCTURED_TWINS:
        raise ValueError(f"unknown twin {twin}, expected one of {STRUCTURED_TWINS}")
    deltas = LONG_FLAT_DELTAS if deltas is None else deltas
    include = twin == "conditioned"
    pieces, folds = [], []
    for fold, (start, end) in enumerate(bounds):
        train, test = frame.iloc[:start].reset_index(drop=True), frame.iloc[start:end].reset_index(drop=True)
        policy = fit_structured(train, include, risk_aversion, feature_l2, prob_cols=prob_cols, cost=cost)
        named = tuple(prob_cols) == tuple(REGIMES)
        train_probs = train[list(prob_cols)].to_numpy(dtype=float)
        order = regime_order(train_probs, train["next_ret"].to_numpy(dtype=float)) if named else None
        pos = policy.positions(test)
        block = {
            "fold": fold,
            "n_train": int(len(train)),
            "n_test": int(len(test)),
            "order": order["ranked"] if named else None,
            "feature_weights_bps": (policy.feature_weights / BPS).tolist(),
        }
        if include:
            block["regime_returns_bps"] = dict(zip(prob_cols, (policy.regime_returns / BPS).tolist()))
        if include and named:
            result = audit_many_v3(
                policy.predictor(test),
                test[list(REGIMES)].to_numpy(dtype=float),
                empirical_banks(train_probs),
                order,
                train_probs.mean(axis=0),
                **deltas,
            )
            block["v3"] = verifier_report(result)
        if not include:
            block["intercept_bps"] = policy.intercept / BPS
        folds.append(block)
        pieces.append(pd.DataFrame({"timestamp": test["timestamp"], "fold": fold, "position": pos, "next_ret": test["next_ret"]}))
    bars = pd.concat(pieces, ignore_index=True)
    bars["ret"] = strategy_returns(bars["position"].to_numpy(), bars["next_ret"].to_numpy(), cost=cost)
    return bars, folds
