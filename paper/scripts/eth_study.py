"""The four-hour study on ETH/USDT, unchanged from BTC: is the BTC verdict BTC-only?

ETH 4h candles are built from the committed 1h history on the BTC study's window (2021-01-01
to 2026-09-22 12:00, the same 12,544 timestamps). Nothing is tuned on ETH: the guarded
causal tracker keeps its BTC settings, the structured bot keeps the recipe chosen on the
synthetic dev paths (structured_l2_0.1) and the risk aversion chosen on BTC.

  prepare     candles, model frame, tracker labels and probabilities, hindsight phases,
              label quality, 4h baselines and the verifier v3 reference check
  audit       the one-bar lag audit and the multi-delay check on the tracker's probabilities
  structured  the structured bot's conditioned and blind twins on folds 2-3 (as on BTC) and
              on all four folds, beside buy-and-hold, momentum and the regime rule

Usage: .venv-cpu/Scripts/python paper/scripts/eth_study.py all
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from causal_4h import LABELLERS, reference_check, write_baselines  # noqa: E402
from crta.baselines import baseline_positions  # noqa: E402
from crta.data import model_frame, resample_ohlcv  # noqa: E402
from crta.dating import hindsight_phases, label_quality  # noqa: E402
from crta.eval import PERIODS, max_drawdown, strategy_returns  # noqa: E402
from crta.leakage import delay_profile, lag_audit  # noqa: E402
from crta.regime import LABELLER_VERSION, REGIMES, labels_current, track_v2  # noqa: E402
from crta.report import label_statistics  # noqa: E402
from labeller_study import score  # noqa: E402
from position_study import RESULTS  # noqa: E402
from rerun_4h import STUDY_END, _jsonable  # noqa: E402

OUT = RESULTS / "eth_4h"
HISTORY = RESULTS / "tf" / "eth_usdt_1h_history.parquet"
BTC_CANDLES = RESULTS / "live" / "btc_usdt_4h.parquet"
MIN_TRAIN = 1080
N_CANDLES = 12544


def _load() -> tuple[pd.DataFrame, dict]:
    frame = pd.read_parquet(OUT / "frame.parquet")
    packed = np.load(OUT / "labels.npz", allow_pickle=False)
    return frame, {k: packed[k] for k in packed.files}


def prepare() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "frame.parquet").exists() and (OUT / "labels.npz").exists():
        if labels_current(OUT / "label_quality.json"):
            print("ETH already prepared", flush=True)
            return
        print(f"ETH labels came from another labeller version; relabelling with {LABELLER_VERSION}", flush=True)
    t0 = time.time()
    hours = pd.read_parquet(HISTORY)
    candles = resample_ohlcv(hours, "4h")
    candles = candles[candles["timestamp"] <= STUDY_END].reset_index(drop=True)
    btc = pd.read_parquet(BTC_CANDLES)
    btc_stamps = pd.to_datetime(btc["timestamp"], utc=True)
    btc_stamps = btc_stamps[btc_stamps <= STUDY_END].reset_index(drop=True)
    if len(candles) != N_CANDLES or not candles["timestamp"].equals(btc_stamps):
        raise RuntimeError(f"ETH has {len(candles)} candles; expected the BTC study's {N_CANDLES} timestamps")
    frame = model_frame(candles)
    spec = LABELLERS["guard_dd"]
    diag: dict = {}
    labels, probs = track_v2(frame[list(spec["cols"])].to_numpy(dtype=float), seed=42, diagnostics=diag, **spec["kwargs"])
    phases = hindsight_phases(frame["close"].to_numpy(dtype=float))
    oos = slice(MIN_TRAIN, len(frame))
    quality = {
        "labeller": "guard_dd",
        "labeller_version": LABELLER_VERSION,
        "settings": {"cols": list(spec["cols"]), **spec["kwargs"]},
        "quality": label_quality(list(labels)[oos], phases[oos]),
        "statistics": label_statistics(list(labels)[oos], frame.iloc[oos], PERIODS, diag),
    }
    frame.to_parquet(OUT / "frame.parquet", index=False)
    np.savez_compressed(OUT / "labels.npz", labels=np.array(labels), probs=probs, phases=phases.astype(str))
    (OUT / "label_quality.json").write_text(json.dumps(_jsonable(quality), indent=2))
    write_baselines(OUT, frame, probs, phases)
    (OUT / "reference_policies.json").write_text(json.dumps(_jsonable(reference_check(frame, probs)), indent=2))
    q = quality["quality"]
    print(f"prepared ETH in {time.time() - t0:.0f}s; label quality {json.dumps(_jsonable(q))[:400]}", flush=True)


def audit() -> None:
    frame, packed = _load()
    oos = slice(MIN_TRAIN, len(frame))
    probs, nxt = packed["probs"][oos], frame["next_ret"].to_numpy(dtype=float)[oos]
    one_bar = lag_audit(probs, nxt, periods=PERIODS)
    profile = delay_profile(probs, nxt, periods=PERIODS, max_delay=10)
    result = {"one_bar": one_bar, "delay_profile": profile}
    (OUT / "audit.json").write_text(json.dumps(_jsonable(result), indent=2))
    print(f"one-bar audit: sharpe {one_bar['sharpe']:+.2f} delayed {one_bar['sharpe_delayed']:+.2f} flagged {one_bar['flagged']}; "
          f"multi-delay flagged {profile['flagged']} (worst step {profile['worst_step']}, drop {profile['worst_drop']:+.2f})", flush=True)


def _baselines(frame: pd.DataFrame, bounds, folds) -> dict:
    mask = np.zeros(len(frame), dtype=bool)
    for fold in folds:
        mask[bounds[fold][0] : bounds[fold][1]] = True
    start = int(np.argmax(mask))
    nxt = frame["next_ret"].to_numpy(dtype=float)
    out = {}
    for name, pos in baseline_positions(frame["close"].to_numpy(dtype=float), frame[list(REGIMES)].to_numpy(dtype=float)).items():
        ret = strategy_returns(pos[mask], nxt[mask], start_position=float(pos[start - 1]) if start > 0 else 0.0)
        out[name] = {"sharpe": float(ret.mean() / ret.std(ddof=1) * np.sqrt(PERIODS)), "total_return": float(np.exp(ret.sum()) - 1.0),
                     "max_drawdown": max_drawdown(ret)}
    return out


def structured() -> None:
    frame4h, packed = _load()
    result = {}
    for label, folds in (("folds_2_3", (2, 3)), ("all_folds", (0, 1, 2, 3))):
        s = score(frame4h, packed["probs"], folds)
        result[label] = {
            "conditioned": {k: v for k, v in s["conditioned"].items() if k != "returns"},
            "blind": {k: v for k, v in s["blind"].items() if k != "returns"},
            "gap": s["gap"],
            "baselines": _baselines(s["frame"], s["bounds"], folds),
        }
        c, b, g = s["conditioned"], s["blind"], s["gap"]
        print(f"{label}: conditioned {c['sharpe']:+.2f} (max DD {c['max_drawdown']:+.1%}, faithful {c['faithful_v3']:.1%}) "
              f"blind {b['sharpe']:+.2f} (max DD {b['max_drawdown']:+.1%}) gap {g['point']:+.2f} [{g['low']:+.2f}, {g['high']:+.2f}]", flush=True)
        print("   baselines:", {k: round(v["sharpe"], 2) for k, v in result[label]["baselines"].items()}, flush=True)
    (OUT / "structured.json").write_text(json.dumps(_jsonable(result), indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("prepare", "audit", "structured", "all"))
    args = parser.parse_args()
    if args.cmd in ("prepare", "all"):
        prepare()
    if args.cmd in ("audit", "all"):
        audit()
    if args.cmd in ("structured", "all"):
        structured()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
