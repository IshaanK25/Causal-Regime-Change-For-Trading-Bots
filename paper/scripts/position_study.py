"""Long/flat twins at the four-hour bar: the daily task's fix applied to the main 4h study.

The four-hour twins of causal_4h.py sit at a position limit on most bars. This study keeps
the 4h bars, folds and filtered probabilities and swaps in the daily task's design:
long/flat positions, 2/4/8-week momentum features, the risk-aware reward
a r - c |a - a_prev| - lambda a^2 sigma^2, and three action heads.

Studies
  longflat_4h  BTC/USDT 4h with the guarded causal tracker (causal_4h_guard_dd).
  synthetic    the synthetic regime market of synthetic_study.py with oracle filtered
               probabilities: the positive control for the same agent.

Selection, fixed before any result and identical to daily_study.py: on folds 0-1 only and
seeds 42-46, a (head, risk aversion) cell passes if the blind and conditioned twins both
have mean position std above 0.05 and a mean share of bars below 0.05 or above 0.95 under
0.80, and the conditioned ablation (v3) averages at least 0.10. Among passing cells the
highest median conditioned Sharpe on folds 0-1 wins; if none passes the highest score
wins and the failure is recorded. The synthetic study is never used to choose: it reuses
the cell chosen on BTC.

The chosen cell is then trained on seeds 42-61. The report gives folds 2-3 for BTC (never
used to choose) and all four folds for the synthetic market, beside buy-and-hold, 2/4/8-week
momentum and the regime rule, with paired seed tests of each regime twin against the
blind twin and deflated Sharpe ratios that count every trained cell and seed as a trial.

Usage:
  .venv-cpu/Scripts/python paper/scripts/position_study.py grid --study longflat_4h --jobs 12
  .venv-cpu/Scripts/python paper/scripts/position_study.py select --study longflat_4h
  .venv-cpu/Scripts/python paper/scripts/position_study.py seeds --study longflat_4h --jobs 12
  .venv-cpu/Scripts/python paper/scripts/position_study.py report --study longflat_4h
  (then the same seeds and report steps with --study synthetic)
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from crta.baselines import BARS_PER_WEEK, baseline_positions  # noqa: E402
from crta.daily import DAILY_FEATURES, LONG_FLAT_DELTAS, MOMENTUM_WEEKS, TWINS, daily_bounds, walk_forward_cell  # noqa: E402
from crta.eval import PERIODS, max_drawdown, strategy_returns, walk_forward_bounds  # noqa: E402
from crta.predictability import momentum_features  # noqa: E402
from crta.regime import REGIMES  # noqa: E402
from crta.stats import deflated_sharpe, paired_seed_test, per_period_sharpe, seed_sharpe_difference, seed_summary  # noqa: E402
from rerun_4h import _jsonable  # noqa: E402

RESULTS = ROOT / "paper" / "results"
STUDIES = {
    "longflat_4h": {"out": RESULTS / "longflat_4h", "source": RESULTS / "causal_4h_guard_dd", "eval_folds": (2, 3)},
    "synthetic": {"out": RESULTS / "synthetic" / "longflat", "source": RESULTS / "synthetic", "eval_folds": (0, 1, 2, 3)},
}
SELECTION_STUDY = "longflat_4h"
HEADS = ("clip01", "tanh01", "beta")
LAMBDAS = (1.0, 2.0, 5.0)
GRID_SEEDS = (42, 43, 44, 45, 46)
SEEDS = tuple(range(42, 62))
SELECT_FOLDS = (0, 1)
MIN_TRAIN = 1080
EXTREME = 0.05
CONSERVATIVE_TRIALS = 200


def _sharpe(ret) -> float | None:
    r = np.asarray(ret, dtype=float)
    if len(r) < 2 or r.std(ddof=1) < 1e-12:
        return None
    return float(r.mean() / r.std(ddof=1) * np.sqrt(PERIODS))


def _extreme_share(pos) -> float:
    pos = np.asarray(pos, dtype=float)
    return float(np.mean((pos < EXTREME) | (pos > 1.0 - EXTREME)))


def build(study: str) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """4h rows with the agent features, momentum and the regime block, and the 4h fold cuts.

    The first eight weeks have no momentum and are dropped; folds cut on the same
    timestamps as the 4h twins' folds.
    """
    source = STUDIES[study]["source"]
    frame4h = pd.read_parquet(source / "frame.parquet")
    frame4h["timestamp"] = pd.to_datetime(frame4h["timestamp"], utc=True)
    probs = np.load(source / "labels.npz")["probs"]
    if len(probs) != len(frame4h):
        raise RuntimeError(f"{study}: {len(probs)} probability rows for {len(frame4h)} bars")
    out = frame4h.copy()
    momentum = momentum_features(out["close"], BARS_PER_WEEK, MOMENTUM_WEEKS)
    for col in momentum.columns:
        out[col] = momentum[col].to_numpy()
    for i, name in enumerate(REGIMES):
        out[name] = probs[:, i]
    out = out.dropna(subset=[*DAILY_FEATURES, "next_ret"]).reset_index(drop=True)
    bounds = daily_bounds(out["timestamp"], frame4h["timestamp"], walk_forward_bounds(len(frame4h), min_train=MIN_TRAIN))
    return out, bounds


def _cell_dir(study: str, head: str, lam: float, twin: str, seed: int) -> Path:
    return STUDIES[study]["out"] / f"{head}_l{lam:g}" / twin / f"seed_{seed}"


def run_job(spec: tuple[str, str, float, str, int]) -> str:
    study, head, lam, twin, seed = spec
    out = _cell_dir(study, head, lam, twin, seed)
    if (out / "eval.json").exists():
        return f"skip {spec}"
    t0 = time.time()
    frame, bounds = build(study)
    bars, folds = walk_forward_cell(frame, bounds, twin, head, lam, seed, LONG_FLAT_DELTAS)
    out.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(out / "bars.parquet", index=False)
    payload = {"study": study, "head": head, "risk_aversion": lam, "twin": twin, "seed": seed, "folds": folds, "seconds": time.time() - t0}
    (out / "eval.json").write_text(json.dumps(_jsonable(payload), indent=2))
    return f"done {spec} in {time.time() - t0:.0f}s"


def _run_many(specs: list, jobs: int) -> None:
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for line in pool.map(run_job, specs):
            print(line, flush=True)


def grid(study: str, jobs: int) -> None:
    if study != SELECTION_STUDY:
        raise SystemExit(f"only {SELECTION_STUDY} runs the grid; {study} reuses its chosen cell")
    _run_many([(study, h, lam, tw, s) for h, lam, tw, s in itertools.product(HEADS, LAMBDAS, TWINS, GRID_SEEDS)], jobs)


def _cell_stats(study: str, head: str, lam: float, twin: str, seed: int, folds: tuple[int, ...]) -> dict:
    out = _cell_dir(study, head, lam, twin, seed)
    bars = pd.read_parquet(out / "bars.parquet")
    payload = json.loads((out / "eval.json").read_text())
    sub = bars[bars["fold"].isin(folds)]
    pos, ret = sub["position"].to_numpy(dtype=float), sub["ret"].to_numpy(dtype=float)
    v3 = [f["v3"] for f in payload["folds"] if f["fold"] in folds and "v3" in f]
    n = sum(b["n"] for b in v3)
    return {
        "sharpe": _sharpe(ret),
        "total_return": float(np.exp(ret.sum()) - 1.0),
        "max_drawdown": max_drawdown(ret),
        "mean_position": float(pos.mean()),
        "position_std": float(pos.std()),
        "extreme_share": _extreme_share(pos),
        "ablation_v3": (sum(b["ablation"] * b["n"] for b in v3) / n) if n else None,
        "faithful_v3": (sum(b["all"] * b["n"] for b in v3) / n) if n else None,
        "returns": ret,
    }


def select(study: str) -> dict:
    if study != SELECTION_STUDY:
        raise SystemExit(f"only {SELECTION_STUDY} is used to choose a cell")
    rows = []
    for head, lam in itertools.product(HEADS, LAMBDAS):
        stats = {tw: [_cell_stats(study, head, lam, tw, s, SELECT_FOLDS) for s in GRID_SEEDS] for tw in TWINS}

        def mean(tw: str, key: str) -> float:
            return float(np.mean([x[key] for x in stats[tw] if x[key] is not None]))

        spread_ok = all(mean(tw, "position_std") > 0.05 and mean(tw, "extreme_share") < 0.80 for tw in ("blind", "conditioned"))
        ablation_ok = mean("conditioned", "ablation_v3") >= 0.10
        rows.append(
            {
                "head": head,
                "risk_aversion": lam,
                "passes": bool(spread_ok and ablation_ok),
                "score": seed_summary([x["sharpe"] for x in stats["conditioned"]])["median"],
                **{f"{tw}_position_std": mean(tw, "position_std") for tw in TWINS},
                **{f"{tw}_extreme_share": mean(tw, "extreme_share") for tw in TWINS},
                "conditioned_ablation_v3": mean("conditioned", "ablation_v3"),
            }
        )
    table = pd.DataFrame(rows)
    pool = table[table["passes"]] if table["passes"].any() else table
    best = pool.loc[pool["score"].idxmax()]
    decision = {"head": best["head"], "risk_aversion": float(best["risk_aversion"]), "fallback": not bool(table["passes"].any())}
    out = STUDIES[study]["out"]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "selection.csv", index=False)
    (out / "selection.json").write_text(json.dumps({"decision": decision, "cells": rows}, indent=2, default=float))
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(table.round(3).to_string(index=False))
    print(json.dumps(decision), flush=True)
    return decision


def _decision() -> dict:
    return json.loads((STUDIES[SELECTION_STUDY]["out"] / "selection.json").read_text())["decision"]


def seeds(study: str, jobs: int) -> None:
    d = _decision()
    _run_many([(study, d["head"], d["risk_aversion"], tw, s) for tw in TWINS for s in SEEDS], jobs)


def _baselines(study: str, frame: pd.DataFrame, bounds, folds) -> dict[str, np.ndarray]:
    mask = np.zeros(len(frame), dtype=bool)
    for fold in folds:
        mask[bounds[fold][0] : bounds[fold][1]] = True
    start = int(np.argmax(mask))
    nxt = frame["next_ret"].to_numpy(dtype=float)
    out = {}
    for name, pos in baseline_positions(frame["close"].to_numpy(dtype=float), frame[list(REGIMES)].to_numpy(dtype=float)).items():
        out[name] = strategy_returns(pos[mask], nxt[mask], start_position=float(pos[start - 1]) if start > 0 else 0.0)
    return out


def _trial_returns(study: str, folds) -> dict[str, np.ndarray]:
    """Every trained cell and seed on the reported folds: the grid (BTC only) and the extra seeds."""
    d = _decision()
    trials = {}
    cells = list(itertools.product(HEADS, LAMBDAS)) if study == SELECTION_STUDY else [(d["head"], d["risk_aversion"])]
    for (head, lam), tw in itertools.product(cells, TWINS):
        seed_list = SEEDS if (head, lam) == (d["head"], d["risk_aversion"]) else GRID_SEEDS
        for s in seed_list:
            trials[f"{head}_l{lam:g}_{tw}_{s}"] = _cell_stats(study, head, lam, tw, s, folds)["returns"]
    return trials


def report(study: str) -> None:
    d = _decision()
    folds = STUDIES[study]["eval_folds"]
    out = STUDIES[study]["out"]
    frame, bounds = build(study)
    base = _baselines(study, frame, bounds, folds)
    trial_returns = {**_trial_returns(study, folds), **{f"baseline_{k}": v for k, v in base.items()}}
    trials = [per_period_sharpe(r) for r in trial_returns.values()]
    cells = {tw: [_cell_stats(study, d["head"], d["risk_aversion"], tw, s, folds) for s in SEEDS] for tw in TWINS}
    summary = {"study": study, "decision": d, "eval_folds": list(folds), "seeds": list(SEEDS), "n_trials": len(trials), "twins": {}, "baselines": {}, "paired": {}}
    rows = []
    keys = ("sharpe", "total_return", "max_drawdown", "position_std", "extreme_share", "ablation_v3", "faithful_v3")
    for tw in TWINS:
        block = {key: seed_summary([c[key] for c in cells[tw]]) for key in keys}
        block["dsr"] = seed_summary([deflated_sharpe(c["returns"], trials)["dsr"] for c in cells[tw]])
        summary["twins"][tw] = block
        rows.append({"twin": tw, **{f"{k}_median": v["median"] for k, v in block.items()}, **{f"{k}_iqr": v["iqr"] for k, v in block.items()}})
    for tw in ("conditioned", "monotone"):
        summary["paired"][f"{tw}_vs_blind"] = {
            "sharpe": paired_seed_test([c["sharpe"] for c in cells[tw]], [c["sharpe"] for c in cells["blind"]]),
            "total_return": paired_seed_test([c["total_return"] for c in cells[tw]], [c["total_return"] for c in cells["blind"]]),
            "sharpe_gap_bootstrap": seed_sharpe_difference(
                np.vstack([c["returns"] for c in cells[tw]]), np.vstack([c["returns"] for c in cells["blind"]]), periods=PERIODS
            ),
        }
    for name, ret in base.items():
        summary["baselines"][name] = {
            "sharpe": _sharpe(ret),
            "total_return": float(np.exp(ret.sum()) - 1.0),
            "max_drawdown": max_drawdown(ret),
            "dsr": deflated_sharpe(ret, trials)["dsr"],
            "dsr_conservative": deflated_sharpe(ret, trials, n_trials=max(CONSERVATIVE_TRIALS, len(trials)))["dsr"],
        }
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "report_twins.csv", index=False)
    pd.DataFrame([{"system": k, **v} for k, v in summary["baselines"].items()]).to_csv(out / "report_baselines.csv", index=False)
    (out / "report.json").write_text(json.dumps(_jsonable(summary), indent=2))
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        cols = ["twin", "sharpe_median", "sharpe_iqr", "total_return_median", "max_drawdown_median",
                "position_std_median", "extreme_share_median", "ablation_v3_median", "faithful_v3_median", "dsr_median"]
        print(pd.DataFrame(rows)[cols].round(3).to_string(index=False))
        print(pd.DataFrame([{"system": k, **v} for k, v in summary["baselines"].items()]).round(3).to_string(index=False))
    print(json.dumps(_jsonable(summary["paired"]), indent=1), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("grid", "select", "seeds", "report"):
        p = sub.add_parser(name)
        p.add_argument("--study", choices=sorted(STUDIES), required=True)
        if name in ("grid", "seeds"):
            p.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    if args.cmd == "grid":
        grid(args.study, args.jobs)
    elif args.cmd == "select":
        select(args.study)
    elif args.cmd == "seeds":
        seeds(args.study, args.jobs)
    else:
        report(args.study)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
