"""Tests for src/research/progress.py and its use in run_worker (offline)."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
import pytest
from rich.console import Console

import src.research.progress as progress_mod
from experiments._template.spec import get_spec
from src.research.progress import sweep_progress
from src.research.runner import evaluate_config, run_worker


class _Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture()
def clock(monkeypatch: pytest.MonkeyPatch) -> _Clock:
    fake = _Clock()
    monkeypatch.setattr(progress_mod, "_now", fake)
    return fake


def _plain() -> tuple[Console, io.StringIO]:
    buffer = io.StringIO()
    return Console(file=buffer, force_terminal=False), buffer


def test_plain_mode_eta_throttle_first_and_last(clock: _Clock) -> None:
    console, buffer = _plain()
    with sweep_progress("desc", 4, console=console, min_interval_s=15.0) as tracker:
        assert tracker.eta_s() is None
        clock.now += 10.0
        tracker.advance()  # Within the 15s window: throttled.
        assert tracker.eta_s() == pytest.approx(30.0)
        clock.now += 10.0
        tracker.advance()  # 20s since the first line: printed.
        clock.now += 1.0
        tracker.advance()
        clock.now += 1.0
        tracker.advance()  # Final item always prints.
    lines = buffer.getvalue().splitlines()
    assert lines[0] == "[desc] 0/4 (0%) elapsed 0s ETA --"
    assert lines[1] == "[desc] 2/4 (50%) elapsed 20s ETA 20s"
    assert lines[2] == "[desc] 4/4 (100%) elapsed 22s ETA 0s"
    assert len(lines) == 3


def test_cached_items_do_not_distort_eta(clock: _Clock) -> None:
    console, _ = _plain()
    with sweep_progress("desc", 100, console=console) as tracker:
        tracker.advance(90, counted=False)
        assert tracker.eta_s() is None and tracker.eta_text() == "--"
        clock.now += 8.0
        tracker.advance(2)
        assert tracker.eta_s() == pytest.approx(8.0 / 2 * 8)


@pytest.mark.parametrize("terminal", [False, True])
def test_exception_propagates_and_console_stays_usable(terminal: bool) -> None:
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=terminal, width=120)
    with pytest.raises(KeyError, match="boom"):
        with sweep_progress("desc", 3, console=console) as tracker:
            tracker.advance()
            raise KeyError("boom")
    console.print("still alive")
    assert "still alive" in buffer.getvalue()
    assert "desc" in buffer.getvalue()


@pytest.mark.parametrize("terminal", [False, True])
def test_cp1252_console_does_not_crash(terminal: bool) -> None:
    raw = io.BytesIO()
    stream = io.TextIOWrapper(raw, encoding="cp1252", errors="strict")
    console = Console(file=stream, force_terminal=terminal, width=120)
    with sweep_progress("delta \u0394 [x]", 2, console=console, min_interval_s=0.0) as tracker:
        tracker.update(status="\u2192 \u2713 status")
        tracker.advance(2)
    stream.flush()
    assert b"2/2" in raw.getvalue()


def test_run_worker_output_is_unchanged(tmp_path: Path) -> None:
    spec = get_spec()
    shard = run_worker(spec, tmp_path, smoke=False)
    rows = [evaluate_config(spec, cfg)[0] for cfg in spec.default_configs()]
    direct = tmp_path / "direct.csv"
    pd.DataFrame(rows).to_csv(direct, index=False)
    assert shard.read_bytes() == direct.read_bytes()


def test_eta_counts_down_while_a_long_item_runs(clock: _Clock) -> None:
    with sweep_progress("desc", 3, console=Console(file=io.StringIO())) as tracker:
        clock.now += 60.0
        tracker.advance()
        assert tracker.eta_s() == pytest.approx(120.0)
        clock.now += 50.0
        assert tracker.eta_s() == pytest.approx(70.0)
        clock.now += 40.0  # Overdue: only the untouched item is left to estimate.
        assert tracker.eta_s() == pytest.approx(60.0)
        tracker.advance(2)
