"""Positive control: the same agents and checks on a market where regimes really matter.

The market (crta.synthetic.DEFAULT_MARKET, path seed STUDY_SEED, both fixed before any
agent was trained) has four sticky regimes with their own drift and volatility. Its oracle
input is the forward filter with the true parameters: causal, and as good as any labeller
can be. If the RL twins and the verifiers work, the conditioned twin should beat the
blind twin here and the risk-ordered verifier should find it faithful. If they do not,
the BTC result cannot separate "no signal" from "an agent that cannot use one".

Steps
  prepare  simulate the candles, build the 4h model frame, oracle probabilities, hindsight
           phases, baselines and the verifier v3 reference check.
  twins    the long/short 4h twins of causal_4h.py (same trainer, budget and verifiers)
           on seeds 42-61 with the oracle probabilities.
  tables   seed summaries, paired conditioned-vs-blind tests and deflated Sharpe ratios.
  tracker  the guarded causal tracker run on the synthetic features, scored against the
           true regimes: can our labeller recover regimes that exist?
  dev      the same market on other paths (seeds 100, 101, ...) under synthetic_dev/:
           the only place where agent recipes are tuned. The study path is held out.
The long/flat twins run through position_study.py --study synthetic.

Usage:
  .venv-cpu/Scripts/python paper/scripts/synthetic_study.py prepare
  .venv-cpu/Scripts/python paper/scripts/synthetic_study.py twins --jobs 12
  .venv-cpu/Scripts/python paper/scripts/synthetic_study.py tables
  .venv-cpu/Scripts/python paper/scripts/synthetic_study.py tracker
  .venv-cpu/Scripts/python paper/scripts/synthetic_study.py dev --path 100
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from causal_4h import LABELLERS, _deflate, _seed_rows, reference_check, twin_comparison, write_baselines  # noqa: E402
from crta.baselines import regime_rule_position  # noqa: E402
from crta.data import HMM_COLS_DD, model_frame  # noqa: E402
from crta.dating import hindsight_phases  # noqa: E402
from crta.eval import PERIODS, sharpe, strategy_returns  # noqa: E402
from crta.regime import REGIMES, track_v2  # noqa: E402
from crta.stats import seed_summary  # noqa: E402
from crta.synthetic import DEFAULT_MARKET, STUDY_SEED, filtered_probs, simulate_market  # noqa: E402
from rerun_4h import _jsonable, walk_forward_seed  # noqa: E402

OUT = ROOT / "paper" / "results" / "synthetic"
DEV = ROOT / "paper" / "results" / "synthetic_dev"
TRACKER_OUT = ROOT / "paper" / "results" / "synthetic_tracker"
TWINS_OUT = OUT / "twins"
N_CANDLES = 12544  # the length of the frozen BTC/USDT prefix
MIN_TRAIN = 1080
SEEDS = tuple(range(42, 62))
LABELLING = "synthetic_oracle"


def _load() -> tuple[pd.DataFrame, dict]:
    frame = pd.read_parquet(OUT / "frame.parquet")
    frame["timestamp"] = pd.to_datetime(frame["timestamp"], utc=True)
    packed = np.load(OUT / "labels.npz", allow_pickle=False)
    return frame, {k: packed[k] for k in packed.files}


def _hit_rates(pred_idx: np.ndarray, states: np.ndarray) -> dict:
    """Share of bars whose argmax is the true regime, overall and per true regime."""
    out = {"all": float(np.mean(pred_idx == states))}
    for i, name in enumerate(REGIMES):
        mask = states == i
        out[name] = float(np.mean(pred_idx[mask] == i)) if mask.any() else None
    return out


def dev_dir(path_seed: int) -> Path:
    return DEV / f"path_{int(path_seed)}"


def prepare(path_seed: int = STUDY_SEED, out: Path = OUT) -> None:
    if path_seed != STUDY_SEED and out == OUT:
        raise ValueError("dev paths go under synthetic_dev/, never into the held-out study folder")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "frame.parquet").exists() and (out / "labels.npz").exists():
        print(f"synthetic path {path_seed} already prepared", flush=True)
        return
    ohlcv, states_all = simulate_market(N_CANDLES, DEFAULT_MARKET, seed=path_seed)
    probs_all = filtered_probs(np.log(ohlcv["close"].to_numpy()) - np.log(ohlcv["close"].shift(1).to_numpy()), DEFAULT_MARKET)
    frame = model_frame(ohlcv)
    rows = np.searchsorted(ohlcv["timestamp"].to_numpy(), frame["timestamp"].to_numpy())
    probs, states = probs_all[rows], states_all[rows]
    labels = np.array(REGIMES)[np.argmax(probs, axis=1)]
    phases = hindsight_phases(frame["close"].to_numpy(dtype=float))
    frame.to_parquet(out / "frame.parquet", index=False)
    np.savez_compressed(out / "labels.npz", labels=labels, probs=probs, states=states, phases=phases.astype(str))
    oos = slice(MIN_TRAIN, len(frame))
    true_names = np.array(REGIMES)[states]
    market = {
        "spec": asdict(DEFAULT_MARKET),
        "path_seed": int(path_seed),
        "n_candles": N_CANDLES,
        "n_model_bars": int(len(frame)),
        "true_share_oos": {name: float(np.mean(true_names[oos] == name)) for name in REGIMES},
        "oracle_hit_rate_oos": _hit_rates(np.argmax(probs[oos], axis=1), states[oos]),
    }
    (out / "market.json").write_text(json.dumps(_jsonable(market), indent=2))
    write_baselines(out, frame, probs, phases)
    (out / "reference_policies.json").write_text(json.dumps(_jsonable(reference_check(frame, probs)), indent=2))
    print(json.dumps(_jsonable(market), indent=1), flush=True)


def run_seed(seed: int) -> str:
    frame, packed = _load()
    t0 = time.time()
    walk_forward_seed(frame, packed["labels"], packed["probs"], LABELLING, seed, TWINS_OUT / "seeds" / f"seed_{seed}")
    return f"done seed {seed} in {time.time() - t0:.0f}s"


def twins(jobs: int) -> None:
    prepare()
    pending = [s for s in SEEDS if not (TWINS_OUT / "seeds" / f"seed_{s}" / "eval.json").exists()]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for line in pool.map(run_seed, pending):
            print(line, flush=True)
    tables()


def tables() -> None:
    frame, packed = _load()
    phases_oos = packed["phases"][MIN_TRAIN:]
    rows, returns = _seed_rows(TWINS_OUT, phases_oos, SEEDS)
    by_seed = pd.DataFrame(rows)
    base_returns = pd.read_parquet(OUT / "baseline_returns.parquet")
    deflated = _deflate({**returns, **{k: base_returns[k].to_numpy(dtype=float) for k in base_returns.columns}})
    for system in ("conditioned", "blind"):
        by_seed[f"{system}_dsr"] = [deflated[f"{system}_seed{seed}"]["dsr"] for seed in SEEDS]
    summary = {col: seed_summary(by_seed[col].tolist()) for col in by_seed.columns if col != "seed"}
    paired = twin_comparison(by_seed, returns, SEEDS, PERIODS)
    TWINS_OUT.mkdir(parents=True, exist_ok=True)
    by_seed.to_csv(TWINS_OUT / "metrics_by_seed.csv", index=False)
    payload = {
        "labelling": LABELLING,
        "seeds": list(SEEDS),
        "n_oos_bars": int(len(phases_oos)),
        "twins_seed_summary": summary,
        "conditioned_vs_blind": paired,
        "baselines": json.loads((OUT / "baselines.json").read_text()),
        "deflated_sharpe": deflated,
        "verifier_v3_reference": json.loads((OUT / "reference_policies.json").read_text()),
    }
    (TWINS_OUT / "summary.json").write_text(json.dumps(_jsonable(payload), indent=2))
    for key in ("conditioned_sharpe", "blind_sharpe", "beats", "conditioned_extreme_share", "blind_extreme_share",
                "ablation_v3", "faithful_v3", "faithful_legacy", "faithful_v2"):
        s = summary[key]
        print(f"{key:26s} median {s['median']:+.3f}  IQR [{s['q25']:+.3f}, {s['q75']:+.3f}]", flush=True)
    print(json.dumps(_jsonable(paired), indent=1), flush=True)


def tracker() -> None:
    """Run the guarded causal tracker on the synthetic features and score it on the true regimes."""
    frame, packed = _load()
    path = OUT / "tracker_labels.npz"
    if path.exists():
        cached = np.load(path)
        labels, probs = cached["labels"], cached["probs"]
    else:
        t0 = time.time()
        frame = frame.copy()
        spec = LABELLERS["guard_dd"]
        labels, probs = track_v2(frame[list(HMM_COLS_DD)].to_numpy(dtype=float), seed=42, **spec["kwargs"])
        labels = np.array(labels)
        np.savez_compressed(path, labels=labels, probs=probs)
        print(f"tracker fitted in {time.time() - t0:.0f}s", flush=True)
    oos = slice(MIN_TRAIN, len(frame))
    states = packed["states"][oos]
    nxt = frame["next_ret"].to_numpy(dtype=float)[oos]
    tracker_idx = np.array([REGIMES.index(name) for name in labels])[oos]
    result = {
        "tracker_hit_rate_oos": _hit_rates(tracker_idx, states),
        "oracle_hit_rate_oos": _hit_rates(np.argmax(packed["probs"][oos], axis=1), states),
        "regime_rule_sharpe": {
            "oracle": sharpe(strategy_returns(regime_rule_position(packed["probs"])[oos], nxt)),
            "tracker": sharpe(strategy_returns(regime_rule_position(probs)[oos], nxt)),
        },
        "tracker_share_oos": {name: float(np.mean(labels[oos] == name)) for name in REGIMES},
    }
    (OUT / "tracker.json").write_text(json.dumps(_jsonable(result), indent=2))
    # The same market fed our own tracker's probabilities, for position_study.py --study synthetic_tracker.
    TRACKER_OUT.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(TRACKER_OUT / "frame.parquet", index=False)
    np.savez_compressed(TRACKER_OUT / "labels.npz", labels=np.asarray(labels), probs=probs, states=packed["states"])
    print(json.dumps(_jsonable(result), indent=1), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p = sub.add_parser("twins")
    p.add_argument("--jobs", type=int, default=12)
    sub.add_parser("tables")
    sub.add_parser("tracker")
    p = sub.add_parser("dev")
    p.add_argument("--path", type=int, required=True)
    args = parser.parse_args()
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "twins":
        twins(args.jobs)
    elif args.cmd == "tables":
        tables()
    elif args.cmd == "dev":
        if args.path == STUDY_SEED:
            raise SystemExit(f"path {STUDY_SEED} is the held-out study path")
        prepare(args.path, dev_dir(args.path))
    else:
        tracker()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
