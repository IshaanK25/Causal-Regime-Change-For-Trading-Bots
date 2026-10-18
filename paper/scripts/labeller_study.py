"""Which regime labeller keeps the structured bot's edge?

On the synthetic market the structured bot passes the positive control with the oracle
input but loses the edge when fed the guarded causal tracker. This study compares the three
labellers of the paper, each at the setting chosen on BTC's early span (no setting is tuned
to the synthetic market):

  guard_dd  the HMM rebirth tracker with the semantic guard and drawdown input
  jump_l20  the statistical jump model, penalty 20
  wk_w42    Wasserstein k-means on 42-bar return windows

Rule, fixed before any of these runs: on the dev paths 100-103 the labeller whose inputs give
the structured bot (recipe structured_l2_0.1, the BTC-chosen risk aversion) the highest
median conditioned Sharpe on folds 2-3 is chosen; the share of bars it names correctly is
reported beside it. The chosen labeller alone is then scored once on the held-out synthetic
path (all four folds; it passes if the block-bootstrap interval of the conditioned-minus-
blind Sharpe lies above zero) and run unchanged on BTC (folds 2-3).

Usage:
  .venv-cpu/Scripts/python paper/scripts/labeller_study.py dev --jobs 12
  .venv-cpu/Scripts/python paper/scripts/labeller_study.py heldout
  .venv-cpu/Scripts/python paper/scripts/labeller_study.py btc
"""

from __future__ import annotations

import argparse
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

from causal_4h import LABELLERS as HMM_LABELLERS  # noqa: E402
from crta.baselines import baseline_positions  # noqa: E402
from crta.data import HMM_COLS_DD  # noqa: E402
from crta.eval import PERIODS, max_drawdown, strategy_returns  # noqa: E402
from crta.jump import track_jump  # noqa: E402
from crta.regime import REGIMES, track_v2  # noqa: E402
from crta.stats import seed_sharpe_difference, seed_summary  # noqa: E402
from crta.structured import walk_forward_structured  # noqa: E402
from crta.wkmeans import track_wkmeans  # noqa: E402
from position_study import DEV, RECIPES, RESULTS, TUNE_FOLDS, _decision, build_frame  # noqa: E402
from rerun_4h import _jsonable  # noqa: E402

OUT = RESULTS / "labeller_study"
LABELLER_NAMES = ("guard_dd", "jump_l20", "wk_w42")
DEV_PATHS = (100, 101, 102, 103)
RECIPE = "structured_l2_0.1"
BURN = 1080
HELD_OUT_FOLDS = (0, 1, 2, 3)
BTC_FOLDS = (2, 3)
BTC_FRAME = RESULTS / "causal_4h_guard_dd" / "frame.parquet"
BTC_PROBS = RESULTS / "causal" / "label_alternatives" / "labels.npz"


def label(frame: pd.DataFrame, name: str) -> tuple[np.ndarray, np.ndarray]:
    """Walk-forward labels and probabilities of one labeller on a 4h model frame."""
    if name == "guard_dd":
        spec = HMM_LABELLERS["guard_dd"]
        labels, probs = track_v2(frame[list(spec["cols"])].to_numpy(dtype=float), seed=42, **spec["kwargs"])
    elif name == "jump_l20":
        labels, probs = track_jump(frame[list(HMM_COLS_DD)].to_numpy(dtype=float), burn=BURN, jump_penalty=20.0, seed=0)
    elif name == "wk_w42":
        labels, probs = track_wkmeans(frame["log_ret"].to_numpy(dtype=float), window=42, burn=BURN, seed=0)
    else:
        raise ValueError(f"unknown labeller {name}, expected one of {LABELLER_NAMES}")
    return np.asarray(labels), np.asarray(probs, dtype=float)


def _source(path: int | None) -> Path:
    return RESULTS / "synthetic" if path is None else DEV / f"path_{path}"


def cached_probs(path: int | None, name: str) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Frame, labels, probabilities and true states of a synthetic path, labels cached on disk."""
    source = _source(path)
    frame = pd.read_parquet(source / "frame.parquet")
    states = np.load(source / "labels.npz")["states"]
    cache = source / f"labels_{name}.npz"
    if cache.exists():
        packed = np.load(cache)
        return frame, packed["labels"], packed["probs"], states
    labels, probs = label(frame, name)
    np.savez_compressed(cache, labels=labels, probs=probs)
    return frame, labels, probs, states


def hit_rate(labels: np.ndarray, states: np.ndarray) -> float:
    names = np.asarray(REGIMES)[states]
    return float(np.mean(np.asarray(labels)[BURN:] == names[BURN:]))


def score(frame4h: pd.DataFrame, probs: np.ndarray, folds: tuple[int, ...]) -> dict:
    """The structured bot's conditioned and blind twins on ``folds``."""
    lam = _decision()["risk_aversion"]
    l2 = RECIPES[RECIPE]["feature_l2"]
    frame, bounds = build_frame(frame4h, probs)
    out = {}
    for twin in ("blind", "conditioned"):
        bars, fold_rows = walk_forward_structured(frame, bounds, twin, lam, l2)
        sub = bars[bars["fold"].isin(folds)]
        ret = sub["ret"].to_numpy(dtype=float)
        out[twin] = {
            "returns": ret,
            "sharpe": float(ret.mean() / ret.std(ddof=1) * np.sqrt(PERIODS)) if ret.std(ddof=1) > 1e-12 else None,
            "total_return": float(np.exp(ret.sum()) - 1.0),
            "max_drawdown": max_drawdown(ret),
            "position_mean": float(sub["position"].mean()),
        }
        if twin == "conditioned":
            v3 = [f["v3"] for f in fold_rows if f["fold"] in folds]
            n = sum(b["n"] for b in v3)
            out[twin]["faithful_v3"] = sum(b["all"] * b["n"] for b in v3) / n
            out[twin]["ablation_v3"] = sum(b["ablation"] * b["n"] for b in v3) / n
    gap = seed_sharpe_difference(out["conditioned"]["returns"][None, :], out["blind"]["returns"][None, :], periods=PERIODS)
    return {"conditioned": out["conditioned"], "blind": out["blind"], "gap": gap, "frame": frame, "bounds": bounds}


def _dev_job(spec: tuple[int, str]) -> dict:
    path, name = spec
    t0 = time.time()
    frame4h, labels, probs, states = cached_probs(path, name)
    s = score(frame4h, probs, TUNE_FOLDS)
    return {
        "path": path,
        "labeller": name,
        "hit_rate": hit_rate(labels, states),
        "conditioned_sharpe": s["conditioned"]["sharpe"],
        "blind_sharpe": s["blind"]["sharpe"],
        "gap": s["gap"]["point"],
        "faithful_v3": s["conditioned"]["faithful_v3"],
        "seconds": time.time() - t0,
    }


def dev(jobs: int) -> dict:
    specs = [(p, n) for p in DEV_PATHS for n in LABELLER_NAMES]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        rows = list(pool.map(_dev_job, specs))
    table = pd.DataFrame(rows)
    summary = []
    for name in LABELLER_NAMES:
        sub = table[table["labeller"] == name]
        summary.append(
            {
                "labeller": name,
                "score": seed_summary(sub["conditioned_sharpe"].tolist())["median"],
                "hit_rate_median": float(sub["hit_rate"].median()),
                "blind_sharpe_median": float(sub["blind_sharpe"].median()),
                "gap_median": float(sub["gap"].median()),
                "faithful_v3_median": float(sub["faithful_v3"].median()),
            }
        )
    ranked = pd.DataFrame(summary)
    chosen = str(ranked.loc[ranked["score"].idxmax(), "labeller"])
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "dev_paths.csv", index=False)
    ranked.to_csv(OUT / "dev_summary.csv", index=False)
    (OUT / "selection.json").write_text(json.dumps(_jsonable({"chosen": chosen, "rule": __doc__.split("Rule, ")[1].split("\n\n")[0], "labellers": summary}), indent=2))
    print(table.round(3).to_string(index=False))
    print(ranked.round(3).to_string(index=False))
    print("chosen:", chosen, flush=True)
    return {"chosen": chosen}


def _chosen() -> str:
    return json.loads((OUT / "selection.json").read_text())["chosen"]


def _public(s: dict) -> dict:
    return {
        "conditioned": {k: v for k, v in s["conditioned"].items() if k != "returns"},
        "blind": {k: v for k, v in s["blind"].items() if k != "returns"},
        "gap": s["gap"],
    }


def heldout() -> None:
    name = _chosen()
    frame4h, labels, probs, states = cached_probs(None, name)
    s = score(frame4h, probs, HELD_OUT_FOLDS)
    result = {"labeller": name, "hit_rate": hit_rate(labels, states), **_public(s), "passes": bool(s["gap"]["low"] > 0.0)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "heldout.json").write_text(json.dumps(_jsonable(result), indent=2))
    print(json.dumps(_jsonable(result), indent=1), flush=True)


def btc() -> None:
    name = _chosen()
    frame4h = pd.read_parquet(BTC_FRAME)
    probs = np.load(BTC_PROBS)[f"probs_{name}"]
    s = score(frame4h, probs, BTC_FOLDS)
    frame, bounds = s["frame"], s["bounds"]
    mask = np.zeros(len(frame), dtype=bool)
    for fold in BTC_FOLDS:
        mask[bounds[fold][0] : bounds[fold][1]] = True
    start = int(np.argmax(mask))
    nxt = frame["next_ret"].to_numpy(dtype=float)
    base = {}
    for system, pos in baseline_positions(frame["close"].to_numpy(dtype=float), frame[list(REGIMES)].to_numpy(dtype=float)).items():
        ret = strategy_returns(pos[mask], nxt[mask], start_position=float(pos[start - 1]))
        base[system] = {"sharpe": float(ret.mean() / ret.std(ddof=1) * np.sqrt(PERIODS)), "max_drawdown": max_drawdown(ret)}
    result = {"labeller": name, "folds": list(BTC_FOLDS), **_public(s), "baselines": base}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "btc.json").write_text(json.dumps(_jsonable(result), indent=2))
    print(json.dumps(_jsonable(result), indent=1), flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("dev")
    p.add_argument("--jobs", type=int, default=12)
    sub.add_parser("heldout")
    sub.add_parser("btc")
    args = parser.parse_args()
    if args.cmd == "dev":
        dev(args.jobs)
    elif args.cmd == "heldout":
        heldout()
    else:
        btc()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
