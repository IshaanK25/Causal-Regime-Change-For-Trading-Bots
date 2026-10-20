"""The study on two non-crypto markets at the daily bar: gold and the S&P 500.

Daily candles downloaded by fetch_markets.py into paper/results/markets. The prices and the
model frames built from them are not committed (Yahoo's terms) but the labels are, so
`prepare` only rebuilds the frame once the prices pass the study's checksum.

Nothing is tuned on these markets: the guarded causal tracker keeps its BTC settings counted in bars (1,080-bar burn-in,
refit every 42 bars, 540-bar drawdown), the structured agent keeps the recipe chosen on the
synthetic dev paths and the risk aversion chosen on BTC, and the folds are the same
walk-forward cuts after 1,080 bars. Sharpe ratios are annualised over 252 trading days and
momentum looks back 2, 4 and 8 weeks of five trading days.

  prepare     model frame, tracker labels and probabilities, hindsight phases, label quality
              and the verifier v3 reference check
  audit       the one-bar lag audit and the multi-delay check
  structured  conditioned and blind structured twins on folds 2-3 and on all folds, beside
              buy-and-hold, momentum and the regime rule

Usage: .venv-cpu/Scripts/python paper/scripts/daily_market_study.py all --market gold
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

from causal_4h import LABELLERS, reference_check  # noqa: E402
from fetch_markets import check, history_path, load_manifest  # noqa: E402
from crta.baselines import baseline_positions  # noqa: E402
from crta.data import model_frame  # noqa: E402
from crta.dating import hindsight_phases, label_quality  # noqa: E402
from crta.eval import max_drawdown, strategy_returns  # noqa: E402
from crta.leakage import delay_profile, lag_audit  # noqa: E402
from crta.regime import LABELLER_VERSION, REGIMES, labels_current, track_v2  # noqa: E402
from crta.stats import seed_sharpe_difference  # noqa: E402
from crta.structured import walk_forward_structured  # noqa: E402
from position_study import RECIPES, _decision, build_frame  # noqa: E402
from rerun_4h import _jsonable  # noqa: E402

RES = ROOT / "paper" / "results"
MARKETS = {"gold": "gold_1d", "spx": "spx_1d", "gld": "gld_1d"}
PERIODS = 252
BARS_PER_WEEK = 5
MIN_TRAIN = 1080


def out_dir(market: str) -> Path:
    return RES / MARKETS[market]


def _load(market: str) -> tuple[pd.DataFrame, dict]:
    out = out_dir(market)
    packed = np.load(out / "labels.npz", allow_pickle=False)
    return pd.read_parquet(out / "frame.parquet"), {k: packed[k] for k in packed.files}


def _sharpe(r: np.ndarray) -> float:
    sd = r.std(ddof=1)
    return float(r.mean() / sd * np.sqrt(PERIODS)) if sd > 1e-12 else 0.0


def load_history(market: str, strict: bool) -> pd.DataFrame:
    """The downloaded candles, checked against the study's checksum.

    ``strict`` stops on a mismatch, because the committed labels were computed from the
    study's prices; without labels a mismatch only warns that results will differ.
    """
    path = history_path(market)
    if not path.exists():
        raise SystemExit(f"{path} is missing. Yahoo Finance prices are not redistributed; download them with\n"
                         "  uv run --no-project --with yfinance --with pyarrow python paper/scripts/fetch_markets.py")
    raw = pd.read_parquet(path)
    ok, message = check(market, raw, load_manifest())
    if not ok and strict:
        raise SystemExit(f"{message}\nThe committed labels.npz was computed from the study's prices. Delete it to rerun "
                         f"the tracker on these prices; the results will then differ from the paper.")
    if not ok:
        print(f"WARNING: {message}; results will differ from the paper", flush=True)
    return raw


def prepare(market: str) -> None:
    """Model frame and labels. With labels committed, only the frame is rebuilt from the prices."""
    out = out_dir(market)
    out.mkdir(parents=True, exist_ok=True)
    current = (out / "labels.npz").exists() and labels_current(out / "label_quality.json")
    if (out / "labels.npz").exists() and not current:
        print(f"{market} labels came from another labeller version; relabelling with {LABELLER_VERSION}", flush=True)
    if (out / "frame.parquet").exists() and current:
        print(f"{market} already prepared", flush=True)
        return
    t0 = time.time()
    if current:
        frame = model_frame(load_history(market, strict=True))
        n_labels = len(np.load(out / "labels.npz")["probs"])
        if n_labels != len(frame):
            raise SystemExit(f"{market}: {len(frame)} model rows but {n_labels} labels; the prices do not match the study's")
        frame.to_parquet(out / "frame.parquet", index=False)
        print(f"rebuilt the {market} frame ({len(frame)} bars) from the downloaded prices", flush=True)
        return
    frame = model_frame(load_history(market, strict=False))
    spec = LABELLERS["guard_dd"]
    labels, probs = track_v2(frame[list(spec["cols"])].to_numpy(dtype=float), seed=42, **spec["kwargs"])
    phases = hindsight_phases(frame["close"].to_numpy(dtype=float))
    oos = slice(MIN_TRAIN, len(frame))
    quality = {
        "market": market,
        "labeller": "guard_dd",
        "labeller_version": LABELLER_VERSION,
        "n_bars": int(len(frame)),
        "first": str(frame["timestamp"].iloc[0]),
        "last": str(frame["timestamp"].iloc[-1]),
        "quality": label_quality(list(labels)[oos], phases[oos]),
    }
    frame.to_parquet(out / "frame.parquet", index=False)
    np.savez_compressed(out / "labels.npz", labels=np.array(labels), probs=probs, phases=phases.astype(str))
    (out / "label_quality.json").write_text(json.dumps(_jsonable(quality), indent=2))
    (out / "reference_policies.json").write_text(json.dumps(_jsonable(reference_check(frame, probs)), indent=2))
    print(f"prepared {market} ({len(frame)} bars) in {time.time() - t0:.0f}s", flush=True)


def audit(market: str) -> None:
    frame, packed = _load(market)
    oos = slice(MIN_TRAIN, len(frame))
    probs, nxt = packed["probs"][oos], frame["next_ret"].to_numpy(dtype=float)[oos]
    result = {"one_bar": lag_audit(probs, nxt, periods=PERIODS), "delay_profile": delay_profile(probs, nxt, periods=PERIODS, max_delay=10)}
    (out_dir(market) / "audit.json").write_text(json.dumps(_jsonable(result), indent=2))
    print(f"{market} one-bar flagged {result['one_bar']['flagged']}, multi-delay flagged {result['delay_profile']['flagged']}", flush=True)


def structured(market: str) -> None:
    frame4h, packed = _load(market)
    frame, bounds = build_frame(frame4h, packed["probs"], bars_per_week=BARS_PER_WEEK)
    lam = _decision()["risk_aversion"]
    l2 = RECIPES["structured_l2_0.1"]["feature_l2"]
    runs = {tw: walk_forward_structured(frame, bounds, tw, lam, l2) for tw in ("blind", "conditioned")}
    bars, faithful = {tw: run[0] for tw, run in runs.items()}, runs["conditioned"][1]
    close, nxt = frame["close"].to_numpy(dtype=float), frame["next_ret"].to_numpy(dtype=float)
    result = {"market": market, "periods_per_year": PERIODS, "bounds": bounds}
    for label, folds in (("folds_2_3", (2, 3)), ("all_folds", (0, 1, 2, 3))):
        rets = {tw: b.loc[b["fold"].isin(folds), "ret"].to_numpy(dtype=float) for tw, b in bars.items()}
        gap = seed_sharpe_difference(rets["conditioned"][None, :], rets["blind"][None, :], periods=PERIODS)
        v3 = [f["v3"] for f in faithful if f["fold"] in folds]
        mask = np.zeros(len(frame), dtype=bool)
        for f in folds:
            mask[bounds[f][0] : bounds[f][1]] = True
        start = int(np.argmax(mask))
        base = {}
        for name, pos in baseline_positions(close, frame[list(REGIMES)].to_numpy(dtype=float), bars_per_week=BARS_PER_WEEK).items():
            ret = strategy_returns(pos[mask], nxt[mask], start_position=float(pos[start - 1]) if start > 0 else 0.0)
            base[name] = {"sharpe": _sharpe(ret), "total_return": float(np.exp(ret.sum()) - 1.0), "max_drawdown": max_drawdown(ret)}
        result[label] = {
            "conditioned": {"sharpe": _sharpe(rets["conditioned"]), "max_drawdown": max_drawdown(rets["conditioned"]),
                            "faithful_v3": sum(b["all"] * b["n"] for b in v3) / sum(b["n"] for b in v3)},
            "blind": {"sharpe": _sharpe(rets["blind"]), "max_drawdown": max_drawdown(rets["blind"])},
            "gap": gap,
            "baselines": base,
        }
        c, b, g = result[label]["conditioned"], result[label]["blind"], gap
        print(f"{market} {label}: conditioned {c['sharpe']:+.2f} (DD {c['max_drawdown']:+.1%}, faithful {c['faithful_v3']:.1%}) "
              f"blind {b['sharpe']:+.2f} gap {g['point']:+.2f} [{g['low']:+.2f}, {g['high']:+.2f}] | "
              + ", ".join(f"{k} {v['sharpe']:+.2f}" for k, v in base.items()), flush=True)
    (out_dir(market) / "structured.json").write_text(json.dumps(_jsonable(result), indent=2))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=("prepare", "audit", "structured", "all"))
    parser.add_argument("--market", choices=sorted(MARKETS), required=True)
    args = parser.parse_args()
    if args.cmd in ("prepare", "all"):
        prepare(args.market)
    if args.cmd in ("audit", "all"):
        audit(args.market)
    if args.cmd in ("structured", "all"):
        structured(args.market)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
