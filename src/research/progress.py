"""Shared progress reporting for long research sweeps: Rich bar on a terminal, plain lines in logs."""

from __future__ import annotations

import time
from contextlib import contextmanager
from typing import Iterator

from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    ProgressColumn,
    Task,
    TaskProgressColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.text import Text

_now = time.monotonic


def _fmt_duration(seconds: float) -> str:
    total = int(round(max(seconds, 0.0)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    if minutes:
        return f"{minutes}m{secs:02d}s"
    return f"{secs}s"


class ProgressTracker:
    """Counts work done and derives an ETA from the items that actually cost time."""

    def __init__(self, description: str, total: int, console: Console, min_interval_s: float) -> None:
        self.description = description
        self.total = int(total)
        self.completed = 0
        self.counted = 0
        self.status = ""
        self._console = console
        self._min_interval_s = float(min_interval_s)
        self._start = _now()
        self._counted_elapsed = 0.0  # Elapsed time at the last item that did real work.
        self._last_print: float | None = None
        self._last_line_state: tuple[int, str] | None = None
        self._bar: Progress | None = None
        self._task_id: int | None = None

    def elapsed_s(self) -> float:
        return _now() - self._start

    def eta_s(self) -> float | None:
        """Average finished-item time x remaining, less time already spent on the current item.

        Cached items are excluded. The average is frozen between items, otherwise the ETA would
        climb while a long trial runs. An overdue item counts as about to finish.
        """
        remaining = max(self.total - self.completed, 0)
        if remaining == 0:
            return 0.0
        if self.counted <= 0:
            return None
        average = self._counted_elapsed / self.counted
        in_progress = self.elapsed_s() - self._counted_elapsed
        return max(average - in_progress, 0.0) + average * (remaining - 1)

    def eta_text(self) -> str:
        eta = self.eta_s()
        return "--" if eta is None else _fmt_duration(eta)

    def safe_text(self, text: str) -> str:
        """Replace characters the console encoding cannot write (e.g. cp1252) instead of crashing."""
        encoding = getattr(self._console.file, "encoding", None) or "utf-8"
        return text.encode(encoding, errors="replace").decode(encoding, errors="replace")

    def advance(self, n: int = 1, *, counted: bool = True) -> None:
        """Mark n items done. Pass counted=False for cached or skipped work so ETA is not distorted."""
        self.completed += int(n)
        if counted:
            self.counted += int(n)
            self._counted_elapsed = self.elapsed_s()
        self._refresh(force=self.completed >= self.total)

    def update(self, *, status: str) -> None:
        self.status = self.safe_text(str(status))
        self._refresh(force=False)

    def _refresh(self, *, force: bool) -> None:
        if self._bar is not None and self._task_id is not None:
            self._bar.update(self._task_id, completed=self.completed, status=self.status)
            return
        now = _now()
        if force or self._last_print is None or now - self._last_print >= self._min_interval_s:
            self.print_line()

    def print_line(self) -> None:
        state = (self.completed, self.status)
        if state == self._last_line_state:
            return
        pct = int(100 * self.completed / self.total) if self.total > 0 else 100
        line = (
            f"[{self.description}] {self.completed}/{self.total} ({pct}%) "
            f"elapsed {_fmt_duration(self.elapsed_s())} ETA {self.eta_text()}"
        )
        if self.status:
            line += f" | {self.status}"
        self._console.file.write(self.safe_text(line) + "\n")
        self._console.file.flush()
        self._last_print = _now()
        self._last_line_state = state


class _EtaColumn(ProgressColumn):
    def __init__(self, tracker: ProgressTracker) -> None:
        super().__init__()
        self._tracker = tracker

    def render(self, task: Task) -> Text:
        return Text(f"ETA {self._tracker.eta_text()}", style="cyan")


@contextmanager
def sweep_progress(
    description: str,
    total: int,
    *,
    console: Console | None = None,
    min_interval_s: float = 15.0,
) -> Iterator[ProgressTracker]:
    """Yield a tracker with `.advance(n)` and `.update(status=...)`; exceptions propagate."""
    active = console if console is not None else Console()
    tracker = ProgressTracker(description, total, active, min_interval_s)

    if not active.is_terminal:
        tracker.print_line()
        try:
            yield tracker
        finally:
            tracker.print_line()
        return

    # No spinner column: its braille frames cannot be encoded on a cp1252 console.
    bar = Progress(
        TextColumn("{task.description}", markup=False),
        BarColumn(),
        MofNCompleteColumn(),
        TaskProgressColumn(),
        TimeElapsedColumn(),
        _EtaColumn(tracker),
        TextColumn("{task.fields[status]}", markup=False),
        console=active,
    )
    with bar:
        tracker._bar = bar
        tracker._task_id = bar.add_task(tracker.safe_text(description), total=total, status="")
        try:
            yield tracker
        finally:
            tracker._bar = None
