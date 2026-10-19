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

Recipes. The PPO settings of that first run (gamma 0.99, ten passes over the training
rows) are the "study" recipe, whose results keep their folders. The other recipes are the
regime-structured bot of crta.structured at three feature penalties; they write under
recipe_<name>/. All recipes are tuned only on dev paths of the synthetic market
(synthetic_dev100-103; folds 2-3; PPO on seeds 42-44, the deterministic structured bot on
one; the BTC-chosen risk aversion), by a rule fixed before the tuning ran: the recipe with
the highest median conditioned Sharpe over those paths and seeds wins. The winner is then
judged once on the held-out synthetic path (study "synthetic"): it passes the positive
control if the 95% seed-and-block bootstrap interval of the conditioned-minus-blind Sharpe
lies above zero. It is then run unchanged on BTC.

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
  .venv-cpu/Scripts/python paper/scripts/position_study.py tune --jobs 12
  .venv-cpu/Scripts/python paper/scripts/position_study.py tune-select
  .venv-cpu/Scripts/python paper/scripts/position_study.py seeds --study synthetic --recipe <name> --jobs 12
  .venv-cpu/Scripts/python paper/scripts/position_study.py report --study synthetic --recipe <name>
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
from crta.structured import STRUCTURED_TWINS, walk_forward_structured  # noqa: E402
from rerun_4h import _jsonable  # noqa: E402

RESULTS = ROOT / "paper" / "results"
DEV = RESULTS / "synthetic_dev"
DEV_PATHS = (100, 101, 102, 103)
STUDIES = {
    "longflat_4h": {"out": RESULTS / "longflat_4h", "source": RESULTS / "causal_4h_guard_dd", "eval_folds": (2, 3)},
    "synthetic": {"out": RESULTS / "synthetic" / "longflat", "source": RESULTS / "synthetic", "eval_folds": (0, 1, 2, 3)},
    # The held-out synthetic path fed the guarded causal tracker instead of the oracle.
    "synthetic_tracker": {"out": RESULTS / "synthetic_tracker" / "longflat", "source": RESULTS / "synthetic_tracker", "eval_folds": (0, 1, 2, 3)},
    **{
        f"synthetic_dev{path}": {"out": DEV / f"path_{path}" / "longflat", "source": DEV / f"path_{path}", "eval_folds": (2, 3)}
        for path in DEV_PATHS
    },
}
DEV_STUDIES = tuple(f"synthetic_dev{path}" for path in DEV_PATHS)
SELECTION_STUDY = "longflat_4h"
HEADS = ("clip01", "tanh01", "beta")
LAMBDAS = (1.0, 2.0, 5.0)
GRID_SEEDS = (42, 43, 44, 45, 46)
SEEDS = tuple(range(42, 62))
SELECT_FOLDS = (0, 1)
MIN_TRAIN = 1080
EXTREME = 0.05
CONSERVATIVE_TRIALS = 200
# Trainer recipes. "study" is the PPO recipe of the first run. A discount of 0 and three
# times the training passes were tried for PPO on dev path 100 first and did not help, so
# the tuning set is that recipe against the structured bot at three feature penalties.
STRUCTURED_L2 = (1e-1, 1e-3, 1e-5)
RECIPES = {
    "study": {"agent": "ppo", "passes": 10, "gamma": 0.99},
    **{f"structured_l2_{l2:g}": {"agent": "structured", "feature_l2": l2} for l2 in STRUCTURED_L2},
}
TUNE_SEEDS = (42, 43, 44)
TUNE_FOLDS = (2, 3)
# The structured bot trains full-batch and deterministically: one seed is all there is.
STRUCTURED_SEEDS = (42,)


def _twins(recipe: str) -> tuple[str, ...]:
    return TWINS if RECIPES[recipe]["agent"] == "ppo" else STRUCTURED_TWINS


def _seeds(recipe: str, tuning: bool = False) -> tuple[int, ...]:
    if RECIPES[recipe]["agent"] == "structured":
        return STRUCTURED_SEEDS
    return TUNE_SEEDS if tuning else SEEDS


def _cell_head(recipe: str, decision: dict) -> str:
    """The PPO action head chosen on BTC, or "structured" for the structured bot."""
    return decision["head"] if RECIPES[recipe]["agent"] == "ppo" else "structured"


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
    probs = np.load(source / "labels.npz")["probs"]
    if len(probs) != len(frame4h):
        raise RuntimeError(f"{study}: {len(probs)} probability rows for {len(frame4h)} bars")
    return build_frame(frame4h, probs)


def build_frame(frame4h: pd.DataFrame, probs, cols: tuple[str, ...] = REGIMES,
                bars_per_week: int = BARS_PER_WEEK) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """The long/flat frame and fold cuts for a model frame and its state probabilities.

    ``cols`` names the probability columns (the four regimes, or K unnamed states) and
    ``bars_per_week`` sets the momentum lookbacks (42 for 4h crypto, 5 for daily markets).
    """
    frame4h = frame4h.copy()
    frame4h["timestamp"] = pd.to_datetime(frame4h["timestamp"], utc=True)
    probs = np.asarray(probs, dtype=float)
    out = frame4h.copy()
    momentum = momentum_features(out["close"], bars_per_week, MOMENTUM_WEEKS)
    for col in momentum.columns:
        out[col] = momentum[col].to_numpy()
    for i, name in enumerate(cols):
        out[name] = probs[:, i]
    out = out.dropna(subset=[*DAILY_FEATURES, "next_ret"]).reset_index(drop=True)
    bounds = daily_bounds(out["timestamp"], frame4h["timestamp"], walk_forward_bounds(len(frame4h), min_train=MIN_TRAIN))
    return out, bounds


def _recipe_root(study: str, recipe: str = "study") -> Path:
    if recipe not in RECIPES:
        raise ValueError(f"unknown recipe {recipe}, expected one of {sorted(RECIPES)}")
    out = STUDIES[study]["out"]
    return out if recipe == "study" else out / f"recipe_{recipe}"


def _cell_dir(study: str, head: str, lam: float, twin: str, seed: int, recipe: str = "study") -> Path:
    return _recipe_root(study, recipe) / f"{head}_l{lam:g}" / twin / f"seed_{seed}"


def run_job(spec: tuple) -> str:
    study, head, lam, twin, seed, *rest = spec
    recipe = rest[0] if rest else "study"
    out = _cell_dir(study, head, lam, twin, seed, recipe)
    if (out / "eval.json").exists():
        return f"skip {spec}"
    t0 = time.time()
    frame, bounds = build(study)
    settings = RECIPES[recipe]
    if settings["agent"] == "structured":
        bars, folds = walk_forward_structured(frame, bounds, twin, lam, settings["feature_l2"], LONG_FLAT_DELTAS)
    else:
        bars, folds = walk_forward_cell(
            frame, bounds, twin, head, lam, seed, LONG_FLAT_DELTAS, passes=settings["passes"], ppo_kwargs={"gamma": settings["gamma"]}
        )
    out.mkdir(parents=True, exist_ok=True)
    bars.to_parquet(out / "bars.parquet", index=False)
    payload = {"study": study, "recipe": recipe, "settings": settings, "head": head, "risk_aversion": lam, "twin": twin,
               "seed": seed, "folds": folds, "seconds": time.time() - t0}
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


def _cell_stats(study: str, head: str, lam: float, twin: str, seed: int, folds: tuple[int, ...], recipe: str = "study") -> dict:
    out = _cell_dir(study, head, lam, twin, seed, recipe)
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


def seeds(study: str, jobs: int, recipe: str = "study") -> None:
    if study in DEV_STUDIES:
        raise SystemExit("dev paths are for tuning only; use tune")
    d = _decision()
    head = _cell_head(recipe, d)
    _run_many([(study, head, d["risk_aversion"], tw, s, recipe) for tw in _twins(recipe) for s in _seeds(recipe)], jobs)


def tune(jobs: int) -> None:
    """Every recipe on the dev paths, blind and conditioned twins."""
    d = _decision()
    specs = [
        (study, _cell_head(recipe, d), d["risk_aversion"], tw, s, recipe)
        for recipe in RECIPES
        for study in DEV_STUDIES
        for tw in ("blind", "conditioned")
        for s in _seeds(recipe, tuning=True)
    ]
    _run_many(specs, jobs)


def tune_select() -> dict:
    """The fixed rule: highest median conditioned Sharpe on folds 2-3 over dev paths and seeds."""
    d = _decision()
    rows = []
    for recipe in RECIPES:
        head = _cell_head(recipe, d)
        stats = {
            tw: [_cell_stats(st, head, d["risk_aversion"], tw, s, TUNE_FOLDS, recipe) for st in DEV_STUDIES for s in _seeds(recipe, True)]
            for tw in ("blind", "conditioned")
        }
        cond = [x["sharpe"] for x in stats["conditioned"]]
        blind = [x["sharpe"] for x in stats["blind"]]
        rows.append(
            {
                "recipe": recipe,
                **RECIPES[recipe],
                "score": seed_summary(cond)["median"],
                "blind_sharpe_median": seed_summary(blind)["median"],
                "gain_over_blind_mean": paired_seed_test(cond, blind)["mean_diff"],
                "conditioned_faithful_v3": seed_summary([x["faithful_v3"] for x in stats["conditioned"]])["median"],
                "conditioned_position_std": seed_summary([x["position_std"] for x in stats["conditioned"]])["median"],
            }
        )
    table = pd.DataFrame(rows)
    best = table.loc[table["score"].idxmax()]
    decision = {"recipe": best["recipe"], **RECIPES[best["recipe"]]}
    DEV.mkdir(parents=True, exist_ok=True)
    table.to_csv(DEV / "tuning.csv", index=False)
    (DEV / "tuning.json").write_text(json.dumps(_jsonable({"decision": decision, "rule": tune_select.__doc__, "recipes": rows}), indent=2))
    print(table.round(3).to_string(index=False))
    print(json.dumps(_jsonable(decision)), flush=True)
    return decision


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


def _trial_returns(study: str, folds, recipe: str = "study") -> dict[str, np.ndarray]:
    """Every trained cell and seed on the reported folds: the grid (BTC only), the extra seeds,
    and the seeds of a later recipe when one is reported."""
    d = _decision()
    trials = {}
    cells = list(itertools.product(HEADS, LAMBDAS)) if study == SELECTION_STUDY else [(d["head"], d["risk_aversion"])]
    # Studies other than BTC count the PPO study-recipe runs only when they were made.
    ran_ppo = study == SELECTION_STUDY or _cell_dir(study, d["head"], d["risk_aversion"], "blind", SEEDS[0]).exists()
    for (head, lam), tw in itertools.product(cells if ran_ppo else [], TWINS):
        seed_list = SEEDS if (head, lam) == (d["head"], d["risk_aversion"]) else GRID_SEEDS
        for s in seed_list:
            trials[f"{head}_l{lam:g}_{tw}_{s}"] = _cell_stats(study, head, lam, tw, s, folds)["returns"]
    if recipe != "study":
        head = _cell_head(recipe, d)
        for tw, s in itertools.product(_twins(recipe), _seeds(recipe)):
            trials[f"{recipe}_{tw}_{s}"] = _cell_stats(study, head, d["risk_aversion"], tw, s, folds, recipe)["returns"]
    return trials


def report(study: str, recipe: str = "study") -> None:
    if study in DEV_STUDIES:
        raise SystemExit("dev paths are for tuning only; use tune-select")
    d = _decision()
    folds = STUDIES[study]["eval_folds"]
    out = _recipe_root(study, recipe)
    frame, bounds = build(study)
    base = _baselines(study, frame, bounds, folds)
    trial_returns = {**_trial_returns(study, folds, recipe), **{f"baseline_{k}": v for k, v in base.items()}}
    trials = [per_period_sharpe(r) for r in trial_returns.values()]
    head, twins, seed_list = _cell_head(recipe, d), _twins(recipe), _seeds(recipe)
    cells = {tw: [_cell_stats(study, head, d["risk_aversion"], tw, s, folds, recipe) for s in seed_list] for tw in twins}
    summary = {"study": study, "recipe": recipe, "settings": RECIPES[recipe], "decision": d, "eval_folds": list(folds),
               "seeds": list(seed_list), "n_trials": len(trials), "twins": {}, "baselines": {}, "paired": {}}
    rows = []
    keys = ("sharpe", "total_return", "max_drawdown", "position_std", "extreme_share", "ablation_v3", "faithful_v3")
    for tw in twins:
        block = {key: seed_summary([c[key] for c in cells[tw]]) for key in keys}
        block["dsr"] = seed_summary([deflated_sharpe(c["returns"], trials)["dsr"] for c in cells[tw]])
        summary["twins"][tw] = block
        rows.append({"twin": tw, **{f"{k}_median": v["median"] for k, v in block.items()}, **{f"{k}_iqr": v["iqr"] for k, v in block.items()}})
    for tw in (t for t in twins if t != "blind"):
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
    gap = summary["paired"]["conditioned_vs_blind"]["sharpe_gap_bootstrap"]
    summary["positive_control_pass"] = bool(gap["low"] > 0.0)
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
    print("conditioned-minus-blind Sharpe interval above zero:", summary["positive_control_pass"], flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("grid", "select", "seeds", "report"):
        p = sub.add_parser(name)
        p.add_argument("--study", choices=sorted(STUDIES), required=True)
        if name in ("grid", "seeds"):
            p.add_argument("--jobs", type=int, default=12)
        if name in ("seeds", "report"):
            p.add_argument("--recipe", choices=sorted(RECIPES), default="study")
    p = sub.add_parser("tune")
    p.add_argument("--jobs", type=int, default=12)
    sub.add_parser("tune-select")
    args = parser.parse_args()
    if args.cmd == "grid":
        grid(args.study, args.jobs)
    elif args.cmd == "select":
        select(args.study)
    elif args.cmd == "seeds":
        seeds(args.study, args.jobs, args.recipe)
    elif args.cmd == "tune":
        tune(args.jobs)
    elif args.cmd == "tune-select":
        tune_select()
    else:
        report(args.study, args.recipe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
