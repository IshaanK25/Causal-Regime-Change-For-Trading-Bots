"""The one-command reproduction plan: tiers, order, and commands that point at real scripts."""

import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "paper" / "scripts"
sys.path.insert(0, str(SCRIPTS))

import reproduce  # noqa: E402
from reproduce import command, missing_prices, plan  # noqa: E402


def test_the_tables_tier_runs_only_table_steps_and_the_full_tier_runs_every_step():
    tables, full = plan("tables", None), plan("full", None)
    assert tables and all(s.tier == "tables" for s in tables)
    assert {s.tier for s in full} == {"tables", "full"}
    assert [s for s in full if s.tier == "tables"] == tables


def test_every_step_names_a_script_that_exists():
    for step in plan("full", None):
        assert (SCRIPTS / step.script).is_file(), step.script


def test_risk_runs_after_every_market_it_reads_and_sensitivity_runs_last():
    names = [s.name for s in plan("full", None)]
    risk = names.index("risk")
    assert all(names.index(m) < risk for m in ("synthetic", "btc", "eth", "gold", "spx"))
    assert names[-1] == "sensitivity"


def test_only_keeps_one_study_and_rejects_an_unknown_name():
    assert {s.name for s in plan("full", "gold")} == {"gold"}
    with pytest.raises(ValueError):
        plan("tables", "no_such_study")


def test_command_fills_in_the_worker_count():
    step = next(s for s in plan("full", "sensitivity"))
    cmd = command(step, "python", 7)
    assert cmd[0] == "python" and cmd[1].endswith("sensitivity_study.py") and cmd[-2:] == ["--jobs", "7"]


def test_the_tables_tier_rebuilds_the_daily_frames_from_downloaded_prices():
    tables = [(s.script, s.args[:1]) for s in plan("tables", None)]
    assert ("daily_market_study.py", ("prepare",)) in tables


def test_missing_prices_are_reported_only_for_steps_that_read_them(tmp_path, monkeypatch):
    absent = (tmp_path / "gold_1d_history.parquet", tmp_path / "spx_1d_history.parquet")
    monkeypatch.setattr(reproduce, "MARKET_FILES", absent)
    assert missing_prices(plan("tables", "gold")) == list(absent)
    assert missing_prices(plan("tables", "btc")) == []
    for path in absent:
        path.write_bytes(b"")
    assert missing_prices(plan("tables", "risk")) == []
