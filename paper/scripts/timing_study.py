"""Do the labellers fail the structured bot because they are late or because they are wrong?

On synthetic dev paths 100-103 (the held-out path is not used), every input below is fed to
the structured bot (recipe structured_l2_0.1, the BTC-chosen risk aversion) and scored on
folds 2-3, beside its accuracy (argmax against the true regime) and its detection delay
(bars from each true switch until the argmax names the new regime):

  oracle                 the forward filter with the true parameters
  oracle delayed d       the same probabilities d bars late (d = 5, 10, 20, 40, 80): on time
                         never, wrong only around switches
  oracle noisy q         each bar replaced with probability q by a random one-hot (q = 0.25,
                         0.75, about the 70% and 41% accuracy of the labellers): on time, often wrong
  guard_dd, jump_l20, wk_w42  the three labellers at their BTC early-span settings

Reading, stated before the runs: if the edge survives the noisy oracle at the labellers'
accuracy but dies at delays like the labellers' detection delays, lateness is the cause.

Usage: .venv-cpu/Scripts/python paper/scripts/timing_study.py --jobs 12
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

from crta.leakage import lag_rows  # noqa: E402
from crta.timing import detection_delays, relabel_noise  # noqa: E402
from labeller_study import DEV_PATHS, LABELLER_NAMES, score  # noqa: E402
from position_study import DEV, RESULTS, TUNE_FOLDS  # noqa: E402
from rerun_4h import _jsonable  # noqa: E402

OUT = RESULTS / "timing_study"
DELAYS = (5, 10, 20, 40, 80)
NOISE = (0.25, 0.75)
MIN_TRAIN = 1080


def _inputs(path: int) -> list[str]:
    return ["oracle", *[f"oracle delayed {d}" for d in DELAYS], *[f"oracle noisy {q:g}" for q in NOISE], *LABELLER_NAMES]


def _probs(path: int, name: str, oracle: np.ndarray) -> np.ndarray:
    if name == "oracle":
        return oracle
    if name.startswith("oracle delayed"):
        return lag_rows(oracle, int(name.split()[-1]))
    if name.startswith("oracle noisy"):
        return relabel_noise(oracle, float(name.split()[-1]), seed=path)
    return np.load(DEV / f"path_{path}" / f"labels_{name}.npz")["probs"]


def _job(spec: tuple[int, str]) -> dict:
    path, name = spec
    source = DEV / f"path_{path}"
    frame4h = pd.read_parquet(source / "frame.parquet")
    packed = np.load(source / "labels.npz")
    probs = _probs(path, name, packed["probs"])
    states = packed["states"]
    oos = slice(MIN_TRAIN, len(states))
    named = np.argmax(probs, axis=1)
    timing = detection_delays(named[oos], states[oos])
    s = score(frame4h, probs, TUNE_FOLDS)
    cond, blind = s["conditioned"]["sharpe"], s["blind"]["sharpe"]
    # A twin that never takes a position has no Sharpe ratio; count it as zero.
    cond, blind = (0.0 if cond is None else cond), (0.0 if blind is None else blind)
    return {
        "path": path,
        "input": name,
        "accuracy": float(np.mean(named[oos] == states[oos])),
        "median_detection_delay": timing["median_delay"],
        "detected_share": timing["detected_share"],
        "conditioned_sharpe": cond,
        "blind_sharpe": blind,
        "gap": cond - blind,
        "conditioned_position_mean": s["conditioned"]["position_mean"],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=12)
    args = parser.parse_args()
    specs = [(p, name) for p in DEV_PATHS for name in _inputs(p)]
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(_job, specs))
    table = pd.DataFrame(rows)
    order = _inputs(DEV_PATHS[0])
    summary = (
        table.groupby("input")[["accuracy", "median_detection_delay", "detected_share", "conditioned_sharpe", "blind_sharpe", "gap"]]
        .median()
        .reindex(order)
        .reset_index()
    )
    OUT.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUT / "by_path.csv", index=False)
    summary.to_csv(OUT / "summary.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(_jsonable({"paths": list(DEV_PATHS), "folds": list(TUNE_FOLDS),
                                                             "rows": summary.to_dict(orient="records")}), indent=2))
    with pd.option_context("display.width", 200):
        print(summary.round(3).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
