"""Rebuild the study's results with one command, in dependency order.

Two tiers:
  tables  rebuild every summary table and JSON from the saved runs (committed bars, labels
          and model weights). Nothing is retrained.
  full    rerun every study: labelling, PPO twins, the structured bot, the daily grid and
          the sensitivity checks, then the tables. Days of CPU time. Each step skips jobs whose
          outputs exist, so a run resumes after an interruption; delete a study's folder under
          paper/results to rerun it from its inputs.

The BTC and ETH candles are committed. Gold and S&P 500 prices are not (Yahoo Finance's terms):
download them once with fetch_markets.py, which checks them against the study's checksums.
The gold, S&P 500, risk and sensitivity steps stop with that command when the prices are
missing. With --check the run ends by listing result files that now differ from the
committed ones; an empty list means the run reproduced them.

Usage:
  .venv-cpu/Scripts/python paper/scripts/reproduce.py --list
  .venv-cpu/Scripts/python paper/scripts/reproduce.py tables --check
  .venv-cpu/Scripts/python paper/scripts/reproduce.py tables --only risk
  .venv-cpu/Scripts/python paper/scripts/reproduce.py full --jobs 6
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import NamedTuple

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = Path(__file__).resolve().parent
STRUCTURED = "structured_l2_0.1"
DEV_PATHS = (100, 101, 102, 103)
MARKET_FILES = tuple(ROOT / "paper" / "results" / "markets" / f"{m}_1d_history.parquet" for m in ("gold", "spx", "gld"))
# Steps that read the downloaded gold and S&P 500 prices or the frames built from them.
PRICE_STEPS = ("gold", "spx", "gld", "risk", "sensitivity")
FETCH = "uv run --no-project --with yfinance --with pyarrow python paper/scripts/fetch_markets.py"


class Step(NamedTuple):
    name: str
    tier: str  # "tables" or "full"
    script: str
    args: tuple[str, ...]


def _steps() -> tuple[Step, ...]:
    jobs = "{jobs}"
    return (
        # The synthetic positive control and the dev paths agents are tuned on.
        Step("synthetic", "full", "synthetic_study.py", ("prepare",)),
        Step("synthetic", "full", "synthetic_study.py", ("tracker",)),
        *(Step("synthetic", "full", "synthetic_study.py", ("dev", "--path", str(p))) for p in DEV_PATHS),
        Step("synthetic", "full", "synthetic_study.py", ("twins", "--jobs", jobs)),
        Step("synthetic", "tables", "synthetic_study.py", ("tables",)),
        # BTC/USDT at four hours: labels, PPO twins, the lag audit and label quality.
        Step("btc", "full", "causal_4h.py", ("prepare",)),
        Step("btc", "full", "causal_4h.py", ("all", "--jobs", jobs)),
        Step("btc", "tables", "causal_4h.py", ("tables",)),
        Step("btc", "full", "leakage_audit.py", ()),
        Step("btc", "full", "label_quality.py", ()),
        # Long/flat PPO and the structured bot, tuned on the dev paths only.
        Step("position", "full", "position_study.py", ("tune", "--jobs", jobs)),
        Step("position", "tables", "position_study.py", ("tune-select",)),
        Step("position", "full", "position_study.py", ("grid", "--study", "longflat_4h", "--jobs", jobs)),
        Step("position", "full", "position_study.py", ("select", "--study", "longflat_4h")),
        Step("position", "full", "position_study.py", ("seeds", "--study", "longflat_4h", "--jobs", jobs)),
        Step("position", "tables", "position_study.py", ("report", "--study", "longflat_4h")),
        *(
            step
            for study in ("synthetic", "synthetic_tracker", "longflat_4h")
            for step in (
                Step("position", "full", "position_study.py", ("seeds", "--study", study, "--recipe", STRUCTURED, "--jobs", jobs)),
                Step("position", "tables", "position_study.py", ("report", "--study", study, "--recipe", STRUCTURED)),
            )
        ),
        # Daily long/flat PPO grid on BTC.
        Step("daily", "full", "daily_study.py", ("grid", "--jobs", jobs)),
        Step("daily", "tables", "daily_study.py", ("select",)),
        Step("daily", "full", "daily_study.py", ("alternatives", "--jobs", jobs)),
        Step("daily", "tables", "daily_study.py", ("report",)),
        # Labellers, timing and the toolkit checks.
        Step("labellers", "full", "labeller_study.py", ("dev", "--jobs", jobs)),
        Step("labellers", "tables", "labeller_study.py", ("heldout",)),
        Step("labellers", "tables", "labeller_study.py", ("btc",)),
        Step("timing", "full", "timing_study.py", ("--jobs", jobs)),
        Step("toolkit", "tables", "toolkit_checks.py", ("leak",)),
        Step("toolkit", "full", "toolkit_checks.py", ("profile",)),
        Step("toolkit", "tables", "toolkit_checks.py", ("thresholds",)),
        # Other markets: ETH at four hours, gold and the S&P 500 daily.
        Step("eth", "full", "eth_study.py", ("prepare",)),
        Step("eth", "tables", "eth_study.py", ("audit",)),
        Step("eth", "tables", "eth_study.py", ("structured",)),
        *(
            Step(market, tier, "daily_market_study.py", (cmd, "--market", market))
            for market in ("gold", "spx", "gld")
            for tier, cmd in (("tables", "prepare"), ("tables", "audit"), ("tables", "structured"))
        ),
        # Risk control on every market, then the sensitivity checks.
        Step("risk", "tables", "risk_study.py", ()),
        Step("sensitivity", "full", "sensitivity_study.py", ("--jobs", jobs)),
    )


def plan(tier: str, only: str | None) -> list[Step]:
    """Steps of a tier in order. The full tier runs every step; tables runs the cheap ones."""
    steps = [s for s in _steps() if tier == "full" or s.tier == "tables"]
    if only is not None:
        steps = [s for s in steps if s.name == only]
        if not steps:
            raise ValueError(f"no {tier} step named {only}; names: {sorted({s.name for s in _steps()})}")
    return steps


def missing_prices(steps: list[Step]) -> list[Path]:
    """Downloaded price files that the planned steps need but that are not on disk."""
    if not any(s.name in PRICE_STEPS for s in steps):
        return []
    return [p for p in MARKET_FILES if not p.exists()]


def command(step: Step, python: str, jobs: int) -> list[str]:
    return [python, str(SCRIPTS / step.script), *(a.replace("{jobs}", str(jobs)) for a in step.args)]


def changed_results() -> list[str]:
    """Result files that differ from the committed ones, as git reports them."""
    out = subprocess.run(
        ["git", "status", "--porcelain", "--", "paper/results"], cwd=ROOT, capture_output=True, text=True, check=True
    )
    return [line[3:] for line in out.stdout.splitlines() if line.strip()]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("tier", nargs="?", choices=("tables", "full"), default="tables")
    parser.add_argument("--only", help="run only the steps with this name, e.g. risk")
    parser.add_argument("--jobs", type=int, default=6, help="worker processes for the steps that train")
    parser.add_argument("--list", action="store_true", help="print the steps and exit")
    parser.add_argument("--check", action="store_true", help="list result files that differ from git afterwards")
    args = parser.parse_args()
    try:
        steps = plan(args.tier, args.only)
    except ValueError as err:
        print(err, file=sys.stderr)
        return 2
    if args.list:
        for i, step in enumerate(steps, 1):
            shown = command(step, "python", args.jobs)[2:]
            print(f"{i:2d}. [{step.tier:6s}] {step.name:12s} paper/scripts/{step.script} {' '.join(shown)}")
        return 0
    missing = missing_prices(steps)
    if missing:
        names = ", ".join(p.name for p in missing)
        print(f"Gold and S&P 500 prices are not in the repository (Yahoo Finance's terms); {names} missing.\n"
              f"Download them once, then rerun:\n  {FETCH}", file=sys.stderr)
        return 2
    t_all = time.time()
    for i, step in enumerate(steps, 1):
        cmd = command(step, sys.executable, args.jobs)
        print(f"[{i}/{len(steps)}] {step.name}: {' '.join(Path(c).name if j < 2 else c for j, c in enumerate(cmd))}", flush=True)
        t0 = time.time()
        done = subprocess.run(cmd, cwd=ROOT)
        if done.returncode != 0:
            print(f"step failed with exit code {done.returncode}: {' '.join(cmd)}", file=sys.stderr)
            return done.returncode
        print(f"    done in {time.time() - t0:.0f}s", flush=True)
    print(f"all {len(steps)} steps done in {(time.time() - t_all) / 60:.1f} min", flush=True)
    if args.check:
        changed = changed_results()
        print("results identical to the committed files" if not changed else "changed result files:\n  " + "\n  ".join(changed))
        return 1 if changed else 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
