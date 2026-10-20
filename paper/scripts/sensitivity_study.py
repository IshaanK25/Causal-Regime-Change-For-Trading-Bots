"""Do the conclusions hinge on the settings we chose?

One setting changes at a time from the base (turnover cost 0.1%, risk aversion 2, the
guarded causal tracker refit every 42 bars with a 540-bar drawdown input, four regimes):

  cost     turnover cost 0, 0.1% and 0.2% (training and scoring)
  lambda   the structured agent's risk aversion 1, 2 and 5
  k        a K-state moment-sorted HMM (crta.kstate) instead of the named tracker, K = 2-6
  stride   the tracker refit every 21, 42 and 84 bars
  dd       the tracker's drawdown input over 270, 540 and 1,080 bars

Markets: the held-out synthetic path (all folds; the oracle input for cost and lambda, the
labeller variants otherwise), BTC/USDT and ETH/USDT at four hours, and gold and the S&P 500 at
the daily bar (folds 2-3; windows counted in bars, as in daily_market_study.py).

Readings, stated before the runs:
  C1  with the oracle the structured agent passes at every cost and risk aversion
      (95% block-bootstrap interval of the conditioned-minus-blind Sharpe above zero);
  C2  on BTC and ETH no setting gives a gain whose interval lies above zero;
  C3  on BTC and ETH the best momentum baseline beats the conditioned agent at every cost;
  C4  on the synthetic path no causal labeller variant passes the positive control.
  C5  on gold and the S&P 500 no setting gives a gain whose interval lies above zero (added
      with those markets, after their base runs and before any of these settings ran on them).

Usage: .venv-cpu/Scripts/python paper/scripts/sensitivity_study.py --jobs 6
(each worker holds a few hundred MB; 12 workers beside other jobs exhausted 16 GB of memory)
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from causal_4h import LABELLERS  # noqa: E402
from crta.baselines import MOMENTUM_WEEKS, momentum_position  # noqa: E402
from crta.data import HMM_COLS_DD, drawdown  # noqa: E402
from crta.eval import PERIODS, TURNOVER_COST, strategy_returns  # noqa: E402
from crta.kstate import track_k  # noqa: E402
from crta.regime import REGIMES, track_v2  # noqa: E402
from crta.stats import seed_sharpe_difference  # noqa: E402
from crta.structured import walk_forward_structured  # noqa: E402
from position_study import RECIPES, build_frame  # noqa: E402
from rerun_4h import _jsonable  # noqa: E402

RES = ROOT / "paper" / "results"
OUT = RES / "sensitivity"
FOUR_HOUR = {"periods": PERIODS, "bars_per_week": 42}
DAILY = {"periods": 252, "bars_per_week": 5}


def _real(folder: str, clock: dict) -> dict:
    labels = RES / folder / "labels.npz"
    return {"dir": RES / folder, "base_probs": labels, "tracker_probs": labels, "folds": (2, 3), **clock}


MARKETS = {
    "synthetic": {"dir": RES / "synthetic", "base_probs": RES / "synthetic" / "labels.npz",
                  "tracker_probs": RES / "synthetic" / "tracker_labels.npz", "folds": (0, 1, 2, 3), **FOUR_HOUR},
    "btc": _real("causal_4h_guard_dd", FOUR_HOUR),
    "eth": _real("eth_4h", FOUR_HOUR),
    "gold": _real("gold_1d", DAILY),
    "spx": _real("spx_1d", DAILY),
}
CRYPTO, DAILY_MARKETS = ("btc", "eth"), ("gold", "spx")
BASE = {"cost": TURNOVER_COST, "lambda": 2.0, "stride": 42, "dd": 540}
SETTINGS = {"cost": (0.0, 0.001, 0.002), "lambda": (1.0, 2.0, 5.0), "k": (2, 3, 4, 5, 6),
            "stride": (21, 42, 84), "dd": (270, 540, 1080)}
L2 = RECIPES["structured_l2_0.1"]["feature_l2"]
MIN_TRAIN = 1080


def _frame(market: str) -> pd.DataFrame:
    return pd.read_parquet(MARKETS[market]["dir"] / "frame.parquet")


def _probs(market: str, kind: str, value) -> tuple[np.ndarray, tuple[str, ...]]:
    """Probabilities and column names for one setting, cached under results/sensitivity."""
    spec = MARKETS[market]
    if kind in ("cost", "lambda"):
        return np.load(spec["base_probs"])["probs"], REGIMES
    if (kind == "stride" and value == BASE["stride"]) or (kind == "dd" and value == BASE["dd"]):
        return np.load(spec["tracker_probs"])["probs"], REGIMES
    cache = OUT / "probs" / f"{market}_{kind}{value}.npz"
    if cache.exists():
        packed = np.load(cache)
        return packed["probs"], tuple(str(c) for c in packed["cols"])
    frame = _frame(market)
    if kind == "k":
        probs = track_k(frame[list(HMM_COLS_DD)].to_numpy(dtype=float), int(value), burn=MIN_TRAIN, seed=42)
        cols = tuple(f"s{i}" for i in range(int(value)))
    else:
        tracker = LABELLERS["guard_dd"]
        kwargs = dict(tracker["kwargs"])
        if kind == "stride":
            kwargs["stride"] = int(value)
        else:
            frame = frame.copy()
            frame["drawdown"] = drawdown(frame["close"], int(value))
        _labels, probs = track_v2(frame[list(tracker["cols"])].to_numpy(dtype=float), seed=42, **kwargs)
        cols = REGIMES
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, probs=probs, cols=np.array(cols))
    return probs, cols


def _sharpe(r: np.ndarray, periods: int) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(periods)) if sd > 1e-12 else 0.0


def run(spec: tuple[str, str, object]) -> dict:
    market, kind, value = spec
    probs, cols = _probs(market, kind, value)
    cost = float(value) if kind == "cost" else BASE["cost"]
    lam = float(value) if kind == "lambda" else BASE["lambda"]
    spec = MARKETS[market]
    periods, folds = spec["periods"], spec["folds"]
    frame, bounds = build_frame(_frame(market), probs, cols, bars_per_week=spec["bars_per_week"])
    rets = {}
    for twin in ("blind", "conditioned"):
        bars, _ = walk_forward_structured(frame, bounds, twin, lam, L2, prob_cols=cols, cost=cost)
        rets[twin] = bars.loc[bars["fold"].isin(folds), "ret"].to_numpy(dtype=float)
    gap = seed_sharpe_difference(rets["conditioned"][None, :], rets["blind"][None, :], periods=periods)
    mask = np.zeros(len(frame), dtype=bool)
    for f in folds:
        mask[bounds[f][0] : bounds[f][1]] = True
    start = int(np.argmax(mask))
    close, nxt = frame["close"].to_numpy(dtype=float), frame["next_ret"].to_numpy(dtype=float)
    momentum = {}
    for weeks in MOMENTUM_WEEKS:
        pos = momentum_position(close, weeks * spec["bars_per_week"])
        momentum[f"{weeks}w"] = _sharpe(strategy_returns(pos[mask], nxt[mask], start_position=float(pos[start - 1]), cost=cost), periods)
    row = {
        "market": market, "setting": kind, "value": value,
        "conditioned": _sharpe(rets["conditioned"], periods), "blind": _sharpe(rets["blind"], periods),
        "gap": gap["point"], "gap_low": gap["low"], "gap_high": gap["high"], "passes": bool(gap["low"] > 0.0),
        "best_momentum": max(momentum.values()), "buy_hold": _sharpe(nxt[mask], periods),
    }
    if market == "synthetic" and cols == REGIMES and kind not in ("cost", "lambda"):
        states = np.load(MARKETS["synthetic"]["dir"] / "labels.npz")["states"]
        row["accuracy"] = float(np.mean(np.argmax(probs, axis=1)[MIN_TRAIN:] == states[MIN_TRAIN:]))
    return row


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    specs = [(m, kind, v) for kind, values in SETTINGS.items() for m in MARKETS for v in values]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(run, specs))
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "sensitivity.csv", index=False)
    checks = {
        "C1_oracle_passes_every_cost_and_lambda": bool(table[(table.market == "synthetic") & table.setting.isin(["cost", "lambda"])].passes.all()),
        "C2_no_btc_eth_gain_above_zero": bool(not table[table.market.isin(CRYPTO)].passes.any()),
        "C3_momentum_beats_conditioned_every_cost": bool(
            (table[table.market.isin(CRYPTO) & (table.setting == "cost")].eval("best_momentum > conditioned")).all()),
        "C4_no_synthetic_labeller_variant_passes": bool(
            not table[(table.market == "synthetic") & table.setting.isin(["k", "stride", "dd"])].passes.any()),
        "C5_no_gold_spx_gain_above_zero": bool(not table[table.market.isin(DAILY_MARKETS)].passes.any()),
    }
    (OUT / "summary.json").write_text(json.dumps(_jsonable({"base": BASE, "settings": SETTINGS, "checks": checks, "rows": rows}), indent=2))
    with pd.option_context("display.width", 220, "display.max_columns", 20):
        print(table.round(2).to_string(index=False), flush=True)
    print(json.dumps(checks, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
