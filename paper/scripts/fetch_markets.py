"""Daily S&P 500 and gold candles from Yahoo Finance, saved under paper/results/markets.

  spx   ^GSPC, the S&P 500 index
  gold  GC=F, continuous front-month COMEX gold futures

Run once; the saved files are committed so every later study reads the same prices.
Usage: uv run --no-project --with yfinance --with pyarrow python paper/scripts/fetch_markets.py
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yfinance as yf

OUT = Path(__file__).resolve().parents[2] / "paper" / "results" / "markets"
TICKERS = {"spx": "^GSPC", "gold": "GC=F"}
START, END = "2000-01-01", "2026-10-01"


def fetch(ticker: str) -> pd.DataFrame:
    raw = yf.download(ticker, start=START, end=END, interval="1d", auto_adjust=False, progress=False)
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)
    out = raw.reset_index().rename(
        columns={"Date": "timestamp", "Open": "open", "High": "high", "Low": "low", "Close": "close", "Volume": "volume"}
    )
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True)
    return out[["timestamp", "open", "high", "low", "close", "volume"]].dropna(subset=["close"]).reset_index(drop=True)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, ticker in TICKERS.items():
        frame = fetch(ticker)
        frame.to_parquet(OUT / f"{name}_1d_history.parquet", index=False)
        print(name, ticker, len(frame), frame["timestamp"].min().date(), frame["timestamp"].max().date(), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
