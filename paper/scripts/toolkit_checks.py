"""Checks of the verification toolkit itself: does the lag audit catch leaks, and do the
faithfulness verdicts survive other thresholds?

leak        The lag audit (crta.leakage.lag_audit, rule fixed before these runs: flag when a
            one-bar delay costs the hand rule more than 0.25 annualised Sharpe with the 95%
            block-bootstrap interval of the cost above zero) on inputs whose leakage is known.
            On the held-out synthetic path: the oracle filter (clean), the oracle smoothed
            inside 42-bar windows (the original bug), the oracle led by 1, 2 and 5 bars
            (planted look-ahead), the guarded causal tracker (clean) and the original smoothed
            tracker v1 (leaky). On BTC: the guarded causal tracker and the published smoothed
            tracker. Out-of-fold bars only.
profile     The multi-delay check (crta.leakage.delay_profile, delays 0-10, a cliff at any
            step under the same rule), added after the one-bar audit missed multi-bar
            leads, so it is scored on a fresh path: synthetic dev path 100 with the same
            input types, plus the two BTC inputs.
thresholds  Faithful share of the risk-ordered verifier with every threshold scaled by
            0.5, 0.75, 1, 1.5 and 2: the reference policies (BTC and synthetic), the
            structured bot's conditioned twin (BTC folds 2-3, synthetic all folds) and the
            4h PPO conditioned twins (BTC, seeds 42-46, whose weights are committed).

Usage:
  .venv-cpu/Scripts/python paper/scripts/toolkit_checks.py leak
  .venv-cpu/Scripts/python paper/scripts/toolkit_checks.py profile
  .venv-cpu/Scripts/python paper/scripts/toolkit_checks.py thresholds
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from crta.daily import LONG_FLAT_DELTAS  # noqa: E402
from crta.data import FEATURE_COLS, HMM_COLS  # noqa: E402
from crta.eval import PERIODS, walk_forward_bounds  # noqa: E402
from crta.leakage import delay_profile, lag_audit, lead_rows  # noqa: E402
from crta.regime import LEGACY_V1, REGIMES, track  # noqa: E402
from crta.structured import walk_forward_structured  # noqa: E402
from crta.synthetic import DEFAULT_MARKET, filtered_probs, window_smoothed_probs  # noqa: E402
from crta.verify import audit_many_v3, empirical_banks, reference_weights, regime_order  # noqa: E402
from position_study import DEV, RECIPES, RESULTS, _decision, build_frame  # noqa: E402
from rerun_4h import _jsonable, _load, _predict_fn  # noqa: E402

OUT = RESULTS / "toolkit_checks"
SYNTH = RESULTS / "synthetic"
BTC = RESULTS / "causal_4h_guard_dd"
PUBLISHED = RESULTS / "4h_rerun" / "labels.npz"
MIN_TRAIN = 1080
LEADS = (1, 2, 5)
SCALES = (0.5, 0.75, 1.0, 1.5, 2.0)
BASE_DELTAS = {"delta_ab": 0.15, "delta_cf": 0.10, "delta_sens": 0.05}
PPO_SEEDS = (42, 43, 44, 45, 46)
STRUCTURED = "structured_l2_0.1"


def _leak_inputs(source: Path = SYNTH) -> list[tuple[str, str, np.ndarray, np.ndarray]]:
    """(market, input name, probabilities, next_ret) for every audited input."""
    synth = pd.read_parquet(source / "frame.parquet")
    r = synth["log_ret"].to_numpy(dtype=float)
    oracle = filtered_probs(r, DEFAULT_MARKET)
    nxt = synth["next_ret"].to_numpy(dtype=float)
    cache = OUT / ("synthetic_tracker_v1_smoothed.npz" if source == SYNTH else f"{source.name}_tracker_v1_smoothed.npz")
    if cache.exists():
        v1 = np.load(cache)["probs"]
    else:
        _labels, v1 = track(synth[list(HMM_COLS)].to_numpy(dtype=float), **LEGACY_V1)
        OUT.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, probs=v1)
    rows = [
        ("synthetic", "oracle filtered (clean)", oracle, nxt),
        ("synthetic", "oracle smoothed in 42-bar windows", window_smoothed_probs(r, DEFAULT_MARKET, 42), nxt),
        *[("synthetic", f"oracle led {k} bar{'s' if k > 1 else ''}", lead_rows(oracle, k), nxt) for k in LEADS],
        ("synthetic", "guarded causal tracker (clean)",
         np.load(source / ("tracker_labels.npz" if source == SYNTH else "labels_guard_dd.npz"))["probs"], nxt),
        ("synthetic", "original smoothed tracker v1", v1, nxt),
    ]
    btc = pd.read_parquet(BTC / "frame.parquet")
    btc_next = btc["next_ret"].to_numpy(dtype=float)
    rows += [
        ("btc", "guarded causal tracker (clean)", np.load(BTC / "labels.npz")["probs"], btc_next),
        ("btc", "published smoothed tracker v1", np.load(PUBLISHED)["probs_v1"], btc_next),
    ]
    return rows


def leak() -> None:
    results = []
    for market, name, probs, nxt in _leak_inputs():
        oos = slice(MIN_TRAIN, len(nxt))
        audit = lag_audit(probs[oos], nxt[oos], periods=PERIODS)
        results.append({"market": market, "input": name, **audit})
        print(f"{market:9s} {name:38s} sharpe {audit['sharpe']:+.2f} delayed {audit['sharpe_delayed']:+.2f} "
              f"drop {audit['drop']:+.2f} [{audit['low']:+.2f}, {audit['high']:+.2f}] flagged {audit['flagged']}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).to_csv(OUT / "leak_test.csv", index=False)
    (OUT / "leak_test.json").write_text(json.dumps(_jsonable({"rule": __doc__.split("leak        ")[1].split("\nthresholds")[0], "inputs": results}), indent=2))


def profile(path: int = 100) -> None:
    results = []
    for market, name, probs, nxt in _leak_inputs(DEV / f"path_{path}"):
        oos = slice(MIN_TRAIN, len(nxt))
        prof = delay_profile(probs[oos], nxt[oos], periods=PERIODS, max_delay=10)
        one_bar = lag_audit(probs[oos], nxt[oos], periods=PERIODS)
        label = f"dev path {path}" if market == "synthetic" else market
        results.append({"market": label, "input": name, "one_bar_flagged": one_bar["flagged"], "profile_flagged": prof["flagged"],
                        "worst_step": prof["worst_step"], "worst_drop": prof["worst_drop"], "sharpe_by_delay": prof["sharpe"]})
        print(f"{label:12s} {name:38s} one-bar {str(one_bar['flagged']):5s} profile {str(prof['flagged']):5s} "
              f"worst step {prof['worst_step']:2d} drop {prof['worst_drop']:+.2f}  sharpe d0..3 "
              + " ".join(f"{x:+.2f}" for x in prof["sharpe"][:4]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(results).drop(columns="sharpe_by_delay").to_csv(OUT / "delay_profile.csv", index=False)
    (OUT / "delay_profile.json").write_text(json.dumps(_jsonable({"path": path, "inputs": results}), indent=2))


def _scaled(base: dict, scale: float) -> dict:
    return {k: v * scale for k, v in base.items()}


def _reference_shares(frame: pd.DataFrame, probs: np.ndarray, deltas: dict) -> dict:
    """Pooled pass rate of the reference policies over the out-of-fold bars."""
    nxt = frame["next_ret"].to_numpy(dtype=float)
    passed = {"faithful": 0, "ignore": 0, "inverted": 0}
    n = 0
    for train_end, test_end in walk_forward_bounds(len(frame), min_train=MIN_TRAIN):
        train, test = probs[:train_end], probs[train_end:test_end]
        order = regime_order(train, nxt[:train_end])
        w = reference_weights(order)
        policies = {
            "faithful": lambda b, w=w: np.clip(np.asarray(b) @ w, -1.0, 1.0),
            "ignore": lambda b: np.full(len(b), 0.5),
            "inverted": lambda b, w=w: np.clip(np.asarray(b) @ -w, -1.0, 1.0),
        }
        for name, policy in policies.items():
            passed[name] += int(audit_many_v3(policy, test, empirical_banks(train), order, train.mean(axis=0), **deltas)["passed"].sum())
        n += len(test)
    return {name: count / n for name, count in passed.items()}


def _structured_share(frame4h: pd.DataFrame, probs: np.ndarray, folds: tuple[int, ...], deltas: dict) -> float:
    frame, bounds = build_frame(frame4h, probs)
    _bars, rows = walk_forward_structured(frame, bounds, "conditioned", _decision()["risk_aversion"], RECIPES[STRUCTURED]["feature_l2"], deltas)
    v3 = [r["v3"] for r in rows if r["fold"] in folds]
    return sum(b["all"] * b["n"] for b in v3) / sum(b["n"] for b in v3)


def _ppo_share(seed: int, frame: pd.DataFrame, probs: np.ndarray, scales) -> dict:
    """Pooled faithful share of one 4h PPO conditioned twin at each threshold scale."""
    bars = pd.read_parquet(BTC / "seeds" / f"seed_{seed}" / "bars.parquet")
    act = bars["action_conditioned"].to_numpy(dtype=float)
    before = np.concatenate([[0.0], act[:-1]])
    nxt = frame["next_ret"].to_numpy(dtype=float)
    passed = {s: 0 for s in scales}
    n = 0
    for fold, (start, end) in enumerate(walk_forward_bounds(len(frame), min_train=MIN_TRAIN)):
        model, _meta = _load(BTC / "seeds" / f"seed_{seed}" / f"fold{fold}_conditioned.zip")
        rows = slice(start - MIN_TRAIN, end - MIN_TRAIN)
        predict = _predict_fn(model, frame[list(FEATURE_COLS)].to_numpy(dtype=float)[start:end], before[rows])
        train = probs[:start]
        order = regime_order(train, nxt[:start])
        for s in scales:
            result = audit_many_v3(predict, probs[start:end], empirical_banks(train), order, train.mean(axis=0), **_scaled(BASE_DELTAS, s))
            passed[s] += int(result["passed"].sum())
        n += end - start
    return {s: passed[s] / n for s in scales}


def thresholds() -> None:
    btc_frame = pd.read_parquet(BTC / "frame.parquet")
    btc_probs = np.load(BTC / "labels.npz")["probs"]
    synth_frame = pd.read_parquet(SYNTH / "frame.parquet")
    synth_probs = np.load(SYNTH / "labels.npz")["probs"]
    rows = []
    for market, frame, probs in (("btc", btc_frame, btc_probs), ("synthetic", synth_frame, synth_probs)):
        shares = {s: _reference_shares(frame, probs, _scaled(BASE_DELTAS, s)) for s in SCALES}
        for policy in ("faithful", "ignore", "inverted"):
            rows.append({"system": f"reference {policy}", "market": market, **{f"x{s:g}": shares[s][policy] for s in SCALES}})
            print(rows[-1], flush=True)
    for market, frame, probs, folds in (("btc", btc_frame, btc_probs, (2, 3)), ("synthetic", synth_frame, synth_probs, (0, 1, 2, 3))):
        rows.append({"system": "structured conditioned", "market": market,
                     **{f"x{s:g}": _structured_share(frame, probs, folds, _scaled(LONG_FLAT_DELTAS, s)) for s in SCALES}})
        print(rows[-1], flush=True)
    per_seed = {seed: _ppo_share(seed, btc_frame, btc_probs, SCALES) for seed in PPO_SEEDS}
    rows.append({"system": "4h PPO conditioned (median of 5 seeds)", "market": "btc",
                 **{f"x{s:g}": float(np.median([per_seed[seed][s] for seed in PPO_SEEDS])) for s in SCALES}})
    print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "threshold_check.csv", index=False)
    (OUT / "threshold_check.json").write_text(json.dumps(_jsonable({"scales": list(SCALES), "rows": rows,
                                                                       "ppo_per_seed": per_seed}), indent=2))
    print(table.round(3).to_string(index=False), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("leak")
    sub.add_parser("thresholds")
    sub.add_parser("profile")
    args = parser.parse_args()
    if args.cmd == "leak":
        leak()
    elif args.cmd == "profile":
        profile()
    else:
        thresholds()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
