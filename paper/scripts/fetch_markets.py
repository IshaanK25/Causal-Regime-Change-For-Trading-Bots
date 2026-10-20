"""Daily S&P 500 and gold candles from Yahoo Finance, saved under paper/results/markets.

  spx   ^GSPC, the S&P 500 index
  gold  GC=F, continuous front-month COMEX gold futures (not roll-adjusted)
  gld   GLD, the SPDR Gold Shares ETF: gold without futures rolls, from November 2004

The prices are not in the repository: Yahoo's terms do not allow redistributing them.
Download them once before the gold and S&P 500 studies. markets/manifest.json records the
row count, date range and a checksum of the prices the study used, and every download is
checked against it, because Yahoo can revise past prices. A download replaces the saved
file only when it matches; otherwise it is kept beside it and the script exits with 1.

Usage:
  uv run --no-project --with yfinance --with pyarrow python paper/scripts/fetch_markets.py
  .venv-cpu/Scripts/python paper/scripts/fetch_markets.py --write-manifest
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[2] / "paper" / "results" / "markets"
MANIFEST = OUT / "manifest.json"
TICKERS = {"spx": "^GSPC", "gold": "GC=F", "gld": "GLD"}
START, END = "2000-01-01", "2026-10-01"
OHLCV = ["open", "high", "low", "close", "volume"]
DECIMALS = 6


def history_path(name: str) -> Path:
    return OUT / f"{name}_1d_history.parquet"


def download_path(name: str) -> Path:
    return OUT / f"{name}_1d_history.download.parquet"


def price_checksum(frame: pd.DataFrame) -> str:
    """SHA-256 of the timestamps (in nanoseconds, whatever their stored unit) and the prices rounded to a millionth."""
    stamps = pd.to_datetime(frame["timestamp"], utc=True).dt.as_unit("ns").astype("int64").to_numpy()
    values = np.round(frame[OHLCV].to_numpy(dtype=float), DECIMALS)
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(stamps).tobytes())
    digest.update(np.ascontiguousarray(values).tobytes())
    return digest.hexdigest()


def describe(frame: pd.DataFrame) -> dict:
    stamps = pd.to_datetime(frame["timestamp"], utc=True)
    return {
        "rows": int(len(frame)),
        "first": str(stamps.min().date()),
        "last": str(stamps.max().date()),
        "sha256": price_checksum(frame),
    }


def load_manifest() -> dict:
    return json.loads(MANIFEST.read_text()) if MANIFEST.exists() else {"files": {}}


def check(name: str, frame: pd.DataFrame, manifest: dict) -> tuple[bool, str]:
    """Whether ``frame`` holds the prices the study used, and what differs if not."""
    recorded = manifest.get("files", {}).get(name)
    if recorded is None:
        return False, f"{name}: no checksum recorded in {MANIFEST.name}"
    found = describe(frame)
    differs = [f"{k} {found[k]} (study: {recorded[k]})" for k in ("rows", "first", "last") if found[k] != recorded[k]]
    if not differs and found["sha256"] != recorded["sha256"]:
        differs = ["prices revised (checksum differs)"]
    if differs:
        return False, f"{name}: " + "; ".join(differs)
    return True, f"{name}: the study's prices ({found['rows']} rows, {found['first']} to {found['last']})"


def fetch(ticker: str) -> pd.DataFrame:
    import yfinance as yf

    raw = yf.download(ticker, start=START, end=END, interval="1d", auto_adjust=False, progress=False)
    if raw is None or raw.empty:
        raise SystemExit(f"Yahoo Finance returned no rows for {ticker}")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    out = raw.reset_index().rename(
        columns={"Date": "timestamp", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    )
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out[["timestamp", *OHLCV]].dropna(subset=["close"]).reset_index(drop=True)


def update(name: str, fetcher, manifest: dict) -> bool:
    """Download beside the saved file; replace it only with the study's prices.

    A download that matches the manifest replaces the saved file. One that does not is
    kept beside it as ``*.download.parquet``, unless there is no saved file yet, in which
    case it becomes the saved file. Returns whether the download matched.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    fresh, saved = download_path(name), history_path(name)
    frame = fetcher()
    frame.to_parquet(fresh, index=False)
    ok, message = check(name, frame, manifest)
    if ok or not saved.exists():
        fresh.replace(saved)
    if ok:
        print(f"matches {message}", flush=True)
    elif saved.exists() and fresh.exists():
        print(f"WARNING, differs from {message}; kept {saved.name}, new download in {fresh.name}", flush=True)
    else:
        print(f"WARNING, differs from {message}; saved it as {saved.name}, results will differ", flush=True)
    return ok


def write_manifest() -> None:
    files = {}
    for name, ticker in TICKERS.items():
        path = history_path(name)
        if not path.exists():
            raise SystemExit(f"{path} is missing; download the prices first")
        files[name] = {"ticker": ticker, **describe(pd.read_parquet(path))}
    payload = {"source": "Yahoo Finance via yfinance", "start": START, "end": END, "decimals": DECIMALS, "files": files}
    MANIFEST.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"wrote {MANIFEST}", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-manifest", action="store_true", help="record the saved files as the study's prices")
    args = parser.parse_args()
    if args.write_manifest:
        write_manifest()
        return 0
    manifest = load_manifest()
    matched = [update(name, lambda ticker=ticker: fetch(ticker), manifest) for name, ticker in TICKERS.items()]
    return 0 if all(matched) else 1


if __name__ == "__main__":
    raise SystemExit(main())
