"""Downloaded prices are checked against the study's checksum, since Yahoo can revise them."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "paper" / "scripts"))

from fetch_markets import check, describe, price_checksum  # noqa: E402


def _prices(n=50, seed=3):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0, 0.01, n)))
    return pd.DataFrame(
        {
            "timestamp": pd.date_range("2020-01-01", periods=n, freq="D", tz="UTC"),
            "open": close,
            "high": close * 1.01,
            "low": close * 0.99,
            "close": close,
            "volume": rng.integers(1, 1000, n).astype(float),
        }
    )


def test_the_checksum_is_stable_and_moves_when_one_close_moves():
    prices = _prices()
    assert price_checksum(prices) == price_checksum(prices.copy())
    revised = prices.copy()
    revised.loc[10, "close"] += 0.01
    assert price_checksum(revised) != price_checksum(prices)


def test_the_checksum_ignores_float_noise_below_a_millionth():
    prices = _prices()
    noisy = prices.copy()
    noisy["close"] = noisy["close"] + 1e-9
    assert price_checksum(noisy) == price_checksum(prices)


def test_the_checksum_does_not_depend_on_the_timestamp_resolution():
    prices = _prices()
    for unit in ("s", "ms", "us"):
        coarse = prices.copy()
        coarse["timestamp"] = coarse["timestamp"].dt.as_unit(unit)
        assert price_checksum(coarse) == price_checksum(prices)


def test_check_accepts_the_recorded_prices_and_names_what_differs():
    prices = _prices()
    manifest = {"files": {"gold": describe(prices)}}
    ok, _ = check("gold", prices, manifest)
    assert ok
    ok, message = check("gold", prices.iloc[:-1], manifest)
    assert not ok and "rows" in message


def test_check_without_a_record_says_so():
    ok, message = check("gold", _prices(), {"files": {}})
    assert not ok and "no checksum" in message


def _setup(tmp_path, monkeypatch, study_prices):
    import fetch_markets

    monkeypatch.setattr(fetch_markets, "OUT", tmp_path)
    return fetch_markets, {"files": {"gold": describe(study_prices)}}


def test_a_matching_download_is_saved(tmp_path, monkeypatch):
    prices = _prices()
    fm, manifest = _setup(tmp_path, monkeypatch, prices)
    assert fm.update("gold", lambda: prices.copy(), manifest)
    assert price_checksum(pd.read_parquet(fm.history_path("gold"))) == price_checksum(prices)
    assert not fm.download_path("gold").exists()


def test_a_revised_download_never_replaces_the_study_prices(tmp_path, monkeypatch):
    prices = _prices()
    fm, manifest = _setup(tmp_path, monkeypatch, prices)
    prices.to_parquet(fm.history_path("gold"), index=False)
    revised = prices.copy()
    revised.loc[5, "close"] += 1.0
    assert not fm.update("gold", lambda: revised, manifest)
    assert price_checksum(pd.read_parquet(fm.history_path("gold"))) == price_checksum(prices)
    assert price_checksum(pd.read_parquet(fm.download_path("gold"))) == price_checksum(revised)


def test_a_revised_download_with_nothing_saved_is_kept_but_reported(tmp_path, monkeypatch):
    prices = _prices()
    fm, manifest = _setup(tmp_path, monkeypatch, prices)
    revised = prices.iloc[:-2]
    assert not fm.update("gold", lambda: revised, manifest)
    assert len(pd.read_parquet(fm.history_path("gold"))) == len(revised)


def test_main_exits_non_zero_when_any_download_differs(tmp_path, monkeypatch):
    prices = _prices()
    fm, manifest = _setup(tmp_path, monkeypatch, prices)
    monkeypatch.setattr(fm, "TICKERS", {"gold": "GC=F"})
    monkeypatch.setattr(fm, "load_manifest", lambda: manifest)
    monkeypatch.setattr(fm, "fetch", lambda ticker: prices.iloc[:-1])
    monkeypatch.setattr(sys, "argv", ["fetch_markets.py"])
    assert fm.main() == 1
