"""Do regime labels help control risk, even where they add no return?

Rule-based systems need no training, so every out-of-fold bar is scored (from bar 1,080):
buy-and-hold and long/flat momentum over 2, 4 and 8 weeks, each alone and with a regime
safety switch that scales the position down by the labeller's filtered probabilities:

  switch        position x clip(1 - p(bear) - p(crisis), 0, 1)
  crisis switch position x clip(1 - p(crisis), 0, 1)

Rule fixed before the first run: a switch reduces tail risk when the 95% paired block-bootstrap
interval of CVaR(with switch) - CVaR(without) lies above zero (CVaR: the mean of the worst 5%
of bar returns; higher is less loss). That run showed the rule is too weak: any switch that
lowers the average position lowers CVaR, timed or not. The claim therefore rests on a control
added after it: the plain system scaled by a constant to the switch's mean exposure (no timing).
A switch *times* risk when the interval of CVaR(switch) - CVaR(exposure-matched) lies above
zero. Sharpe differences and maximum drawdowns are reported beside both. Buy-and-hold with the
bear-and-crisis switch is the paper's regime rule.

Markets: the held-out synthetic path with the oracle and with the guarded causal tracker (the
positive control), BTC/USDT and ETH/USDT at four hours, and gold and the S&P 500 at the daily
bar once their studies have been prepared.

Usage: .venv-cpu/Scripts/python paper/scripts/risk_study.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from crta.baselines import MOMENTUM_WEEKS, momentum_position  # noqa: E402
from crta.eval import max_drawdown, strategy_returns  # noqa: E402
from crta.regime import REGIMES  # noqa: E402
from crta.stats import block_bootstrap_difference, cvar  # noqa: E402
from rerun_4h import _jsonable  # noqa: E402

RES = ROOT / "paper" / "results"
OUT = RES / "risk_study"
MIN_TRAIN = 1080
ALPHA = 0.05
# name: (frame, probabilities file, key, bars per year, bars per week)
MARKETS = {
    "synthetic_oracle": (RES / "synthetic" / "frame.parquet", RES / "synthetic" / "labels.npz", "probs", 6 * 365, 42),
    "synthetic_tracker": (RES / "synthetic" / "frame.parquet", RES / "synthetic" / "tracker_labels.npz", "probs", 6 * 365, 42),
    "btc_4h": (RES / "causal_4h_guard_dd" / "frame.parquet", RES / "causal_4h_guard_dd" / "labels.npz", "probs", 6 * 365, 42),
    "eth_4h": (RES / "eth_4h" / "frame.parquet", RES / "eth_4h" / "labels.npz", "probs", 6 * 365, 42),
    "gold_1d": (RES / "gold_1d" / "frame.parquet", RES / "gold_1d" / "labels.npz", "probs", 252, 5),
    "spx_1d": (RES / "spx_1d" / "frame.parquet", RES / "spx_1d" / "labels.npz", "probs", 252, 5),
    "gld_1d": (RES / "gld_1d" / "frame.parquet", RES / "gld_1d" / "labels.npz", "probs", 252, 5),
}
SWITCHES = ("switch", "crisis switch")


def switch_weight(probs: np.ndarray, kind: str) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if kind == "switch":
        return np.clip(1.0 - p[:, REGIMES.index("bear")] - p[:, REGIMES.index("crisis")], 0.0, 1.0)
    if kind == "crisis switch":
        return np.clip(1.0 - p[:, REGIMES.index("crisis")], 0.0, 1.0)
    raise ValueError(f"unknown switch {kind}, expected one of {SWITCHES}")


def _metrics(ret: np.ndarray, periods: int) -> dict:
    sd = ret.std(ddof=1)
    return {
        "sharpe": float(ret.mean() / sd * np.sqrt(periods)) if sd > 1e-12 else 0.0,
        "total_return": float(np.exp(ret.sum()) - 1.0),
        "max_drawdown": max_drawdown(ret),
        "cvar_5": cvar(ret, ALPHA),
        "exposure": None,
    }


def _sharpe_fn(periods: int):
    def fn(r: np.ndarray) -> float:
        sd = r.std(ddof=1)
        return float(r.mean() / sd * np.sqrt(periods)) if sd > 1e-12 else 0.0

    return fn


def run_market(name: str) -> dict | None:
    frame_path, probs_path, key, periods, per_week = MARKETS[name]
    if not frame_path.exists() or not probs_path.exists():
        print(f"skip {name}: not prepared", flush=True)
        return None
    frame = pd.read_parquet(frame_path)
    probs = np.load(probs_path)[key]
    if len(probs) != len(frame):
        raise RuntimeError(f"{name}: {len(probs)} probability rows for {len(frame)} bars")
    close = frame["close"].to_numpy(dtype=float)
    nxt = frame["next_ret"].to_numpy(dtype=float)
    oos = slice(MIN_TRAIN, len(frame))
    base = {"buy and hold": np.ones(len(frame))}
    for weeks in MOMENTUM_WEEKS:
        base[f"momentum {weeks}w"] = momentum_position(close, weeks * per_week)
    systems, comparisons = {}, []
    for bname, pos in base.items():
        plain = strategy_returns(pos[oos], nxt[oos], start_position=float(pos[MIN_TRAIN - 1]))
        systems[bname] = {**_metrics(plain, periods), "exposure": float(pos[oos].mean())}
        for kind in SWITCHES:
            switched_pos = pos * switch_weight(probs, kind)
            switched = strategy_returns(switched_pos[oos], nxt[oos], start_position=float(switched_pos[MIN_TRAIN - 1]))
            label = f"{bname} + {kind}"
            systems[label] = {**_metrics(switched, periods), "exposure": float(switched_pos[oos].mean())}
            d_cvar = block_bootstrap_difference(switched, plain, lambda r: cvar(r, ALPHA))
            d_sharpe = block_bootstrap_difference(switched, plain, _sharpe_fn(periods))
            # Same mean exposure as the switch, no timing: the plain position scaled by a constant.
            scale = float(switched_pos[oos].mean() / pos[oos].mean()) if pos[oos].mean() > 0 else 0.0
            matched = strategy_returns(scale * pos[oos], nxt[oos], start_position=float(scale * pos[MIN_TRAIN - 1]))
            m_cvar = block_bootstrap_difference(switched, matched, lambda r: cvar(r, ALPHA))
            m_sharpe = block_bootstrap_difference(switched, matched, _sharpe_fn(periods))
            comparisons.append(
                {
                    "market": name,
                    "base": bname,
                    "switch": kind,
                    "cvar_plain": systems[bname]["cvar_5"],
                    "cvar_switched": systems[label]["cvar_5"],
                    "cvar_gain": d_cvar["point"],
                    "cvar_gain_low": d_cvar["low"],
                    "cvar_gain_high": d_cvar["high"],
                    "reduces_tail_risk": bool(d_cvar["low"] > 0.0),
                    "sharpe_plain": systems[bname]["sharpe"],
                    "sharpe_switched": systems[label]["sharpe"],
                    "sharpe_gain": d_sharpe["point"],
                    "sharpe_gain_low": d_sharpe["low"],
                    "sharpe_gain_high": d_sharpe["high"],
                    "max_dd_plain": systems[bname]["max_drawdown"],
                    "max_dd_switched": systems[label]["max_drawdown"],
                    "exposure_switched": systems[label]["exposure"],
                    "exposure_scale": scale,
                    "cvar_matched": cvar(matched, ALPHA),
                    "cvar_vs_matched": m_cvar["point"],
                    "cvar_vs_matched_low": m_cvar["low"],
                    "cvar_vs_matched_high": m_cvar["high"],
                    "times_tail_risk": bool(m_cvar["low"] > 0.0),
                    "max_dd_matched": max_drawdown(matched),
                    "sharpe_vs_matched": m_sharpe["point"],
                    "sharpe_vs_matched_low": m_sharpe["low"],
                    "sharpe_vs_matched_high": m_sharpe["high"],
                }
            )
    result = {"market": name, "periods_per_year": periods, "n_bars": int(len(frame) - MIN_TRAIN), "alpha": ALPHA,
              "systems": systems, "comparisons": comparisons}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(_jsonable(result), indent=2))
    return result


def main() -> int:
    rows = []
    for name in MARKETS:
        result = run_market(name)
        if result:
            rows.extend(result["comparisons"])
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "comparisons.csv", index=False)
    cols = ["market", "base", "switch", "exposure_scale", "reduces_tail_risk", "cvar_vs_matched", "cvar_vs_matched_low",
            "cvar_vs_matched_high", "times_tail_risk", "sharpe_vs_matched", "sharpe_vs_matched_low", "sharpe_vs_matched_high",
            "max_dd_plain", "max_dd_matched", "max_dd_switched"]
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        out = table[cols].copy()
        for c in ("cvar_vs_matched", "cvar_vs_matched_low", "cvar_vs_matched_high"):
            out[c] = out[c] * 1e4  # basis points per bar
        print(out.round(2).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
