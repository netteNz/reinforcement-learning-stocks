"""Tests for scripts/run_daily_carry.py and scripts/carry_sync.py (fake runner, no network)."""

from __future__ import annotations

import hashlib
import json
import shlex
from pathlib import Path

import pandas as pd
import pytest

from scripts.carry_sync import Target, parse_target, sync
from scripts.run_daily_carry import main, resolve_sync_target

TARGET = Target("pi", "/srv/signals")


class FakeRemote:
    """Interprets the handful of remote commands the sync issues against an in-memory directory."""

    def __init__(self, files: dict[str, bytes], *, corrupt: str = "", fail_scp: bool = False) -> None:
        self.files = dict(files)
        self.corrupt = corrupt
        self.fail_scp = fail_scp
        self.commands: list[str] = []
        self.renamed: list[str] = []

    def __call__(self, argv: list[str], cwd: Path | None) -> str:
        assert argv[1:3] in (["-o", "BatchMode=yes"], ["-q", "-o"])
        assert "BatchMode=yes" in argv
        if argv[0] == "scp":
            assert argv[-1] == "pi:/srv/signals/"
            assert cwd is not None
            sources = argv[argv.index("BatchMode=yes") + 1 : -1]
            for i, src in enumerate(sources):
                name = src.removeprefix("./")
                assert name.startswith(".carry_sync_")
                if self.fail_scp and i == 2:
                    raise RuntimeError("scp failed")
                data = (cwd / name).read_bytes()
                self.files[name] = data + b"x" if self.corrupt and name.endswith(self.corrupt) else data
            self.commands.append("scp")
            return ""
        assert argv[0] == "ssh" and argv[3] == "pi"
        command = argv[4]
        self.commands.append(command)
        out: list[str] = []
        for part in command.split(" && "):
            words = shlex.split(part)
            if words[0] == "ls":
                out += sorted(n for n in self.files if not n.startswith("."))
            elif words[0] == "sha256sum":
                out += [f"{hashlib.sha256(self.files[n]).hexdigest()}  {n}" for n in words[2:]]
            elif words[0] == "mv":
                self.files[words[4]] = self.files.pop(words[3])
                self.renamed.append(words[4])
            elif words[0] == "rm":
                for name in words[3:]:
                    self.files.pop(name, None)
            else:
                assert words == ["cd", "/srv/signals"]
        return "\n".join(out) + "\n"


LIVE = {
    "btc-usd_signals.json": b"old-btc",
    "luna-usd_signals.json": b"old-luna",
    "rankings_crypto_carry_v2.json": b"old-v2",
    "rankings_latest.json": b"old-latest",
    "rankings_hyperliquid_carry_live.json": b"old-live",
    "nvda_signals.json": b"stock",
    "amd_signals.json": b"stock",
    "notes.txt": b"keep",
}


def _local_dir(tmp_path: Path, **overrides: object) -> Path:
    local = tmp_path / "local"
    local.mkdir(exist_ok=True)
    latest = {
        "as_of_utc": "2026-12-27T00:00:00Z",
        "eligibility_verified": True,
        "production_ready": False,
        "rankings": [{"symbol": "BTC-USD"}, {"symbol": "ETH-USD"}],
    }
    latest.update(overrides)
    for name in ("rankings_latest.json", "rankings_hyperliquid_carry_live.json"):
        (local / name).write_text(json.dumps(latest), encoding="utf-8")
    for name in ("btc-usd_signals.json", "eth-usd_signals.json", "nvda_signals.json"):
        (local / name).write_text(name, encoding="utf-8")
    return local


def test_sync_orders_renames_and_leaves_stock_files(tmp_path: Path) -> None:
    remote = FakeRemote(LIVE)
    plan = sync(TARGET, _local_dir(tmp_path), remote)
    assert remote.renamed == [
        "btc-usd_signals.json",
        "eth-usd_signals.json",
        "rankings_hyperliquid_carry_live.json",
        "rankings_latest.json",
    ]
    assert plan.add == ["eth-usd_signals.json"]
    assert plan.remove == ["luna-usd_signals.json", "rankings_crypto_carry_v2.json"]
    assert plan.untouched == ["amd_signals.json", "notes.txt", "nvda_signals.json"]
    assert set(remote.files) == {
        "btc-usd_signals.json", "eth-usd_signals.json", "rankings_latest.json",
        "rankings_hyperliquid_carry_live.json", "nvda_signals.json", "amd_signals.json", "notes.txt",
    }
    assert remote.files["nvda_signals.json"] == b"stock"  # the local stock file is never sent
    assert remote.files["btc-usd_signals.json"] == b"btc-usd_signals.json"
    # Stale files go only after every rename.
    assert remote.commands[-1].endswith("rm -f -- luna-usd_signals.json rankings_crypto_carry_v2.json")


@pytest.mark.parametrize("kwargs", [{"corrupt": "eth-usd_signals.json"}, {"fail_scp": True}])
def test_upload_or_checksum_failure_leaves_live_files_alone(tmp_path: Path, kwargs: dict) -> None:
    remote = FakeRemote(LIVE, **kwargs)
    with pytest.raises(RuntimeError, match="verification failed|scp failed"):
        sync(TARGET, _local_dir(tmp_path), remote)
    assert remote.files == LIVE  # temp files cleaned up, nothing renamed or removed
    assert remote.renamed == []


def test_dry_run_lists_changes_and_only_reads(tmp_path: Path) -> None:
    remote = FakeRemote(LIVE)
    plan = sync(TARGET, _local_dir(tmp_path), remote, dry_run=True)
    assert plan.replace == ["btc-usd_signals.json", "rankings_hyperliquid_carry_live.json", "rankings_latest.json"]
    assert plan.add == ["eth-usd_signals.json"]
    assert plan.remove == ["luna-usd_signals.json", "rankings_crypto_carry_v2.json"]
    assert remote.files == LIVE
    assert remote.commands == ["ls -1 -- /srv/signals"]


@pytest.mark.parametrize(
    "overrides",
    [
        {"eligibility_verified": False},
        {"production_ready": True},
        {"rankings": []},
        {"rankings": [{"symbol": "SOL-USD"}]},  # ranked coin with no signal file
    ],
)
def test_sync_refuses_unsafe_books(tmp_path: Path, overrides: dict) -> None:
    remote = FakeRemote(LIVE)
    with pytest.raises(RuntimeError, match="Refusing to sync"):
        sync(TARGET, _local_dir(tmp_path, **overrides), remote)
    assert remote.commands == []


@pytest.mark.parametrize(
    "text",
    [
        "pi", "pi:", ":/srv", "pi:relative", "pi:/", "-oProxyCommand=x:/srv", "pi:/srv/../etc",
        "pi:/srv;rm -rf /", "pi:/srv/$(id)", "pi:/srv dir", "p i:/srv", "user@pi:/srv", "pi:/srv\nx",
        "pi;x:/srv", "pi:/srv`id`", "pi:/srv/*",
    ],
)
def test_hostile_target_strings_are_rejected(text: str) -> None:
    with pytest.raises(ValueError, match="Invalid sync target"):
        parse_target(text)


def test_valid_target() -> None:
    assert parse_target("pi:/home/x/tradeview/signals/") == Target("pi", "/home/x/tradeview/signals")


def test_sync_target_from_env_then_dotenv(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OTHER=1\nCARRY_SYNC_TARGET=pi:/srv/a\n", encoding="utf-8")
    assert resolve_sync_target({}, env_file) == "pi:/srv/a"
    assert resolve_sync_target({"CARRY_SYNC_TARGET": "pi:/srv/b"}, env_file) == "pi:/srv/b"
    assert resolve_sync_target({}, tmp_path / "absent") is None


class Steps:
    """Stands in for the subprocesses; the snapshot step writes the rankings and log."""

    def __init__(self, tmp_path: Path, *, as_of: str = "2026-12-27", codes: dict | None = None, logs: bool = True):
        self.tmp = tmp_path
        self.as_of = as_of
        self.codes = codes or {}
        self.logs = logs
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str]) -> int:
        script = Path(argv[1]).name
        self.calls.append(argv)
        if script == "live_carry_snapshot.py" and not self.codes.get(script):
            out = self.tmp / "sig"
            out.mkdir(exist_ok=True)
            (out / "rankings_latest.json").write_text(
                json.dumps({"as_of_utc": f"{self.as_of}T00:00:00Z"}), encoding="utf-8"
            )
            if self.logs:
                (self.tmp / "paper.jsonl").write_text("{}\n", encoding="utf-8")
        return self.codes.get(script, 0)

    @property
    def names(self) -> list[str]:
        return [Path(c[1]).name for c in self.calls]


def _daily(tmp_path: Path, steps: Steps, *extra: str, env: dict | None = None) -> int:
    argv = ["--out-dir", str(tmp_path / "sig"), "--paper-log", str(tmp_path / "paper.jsonl"), *extra]
    return main(
        argv,
        run_step=steps,
        env={"CARRY_SYNC_TARGET": "pi:/srv/a"} if env is None else env,
        env_file=tmp_path / "no.env",
        now_utc=pd.Timestamp("2026-12-28T12:00:00Z"),
    )


ALL_STEPS = ["live_carry_snapshot.py", "score_paper_log.py", "carry_sync.py"]


def test_daily_runs_all_steps_and_passes_scratch_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = Steps(tmp_path)
    assert _daily(tmp_path, steps, "--hl-candle-cache", str(tmp_path / "hl.parquet")) == 0
    assert steps.names == ALL_STEPS
    snapshot, score, sync_call = steps.calls
    assert "--out-dir" in snapshot and "--hl-candle-cache" in snapshot
    assert "--paper-log" in score and "--out-dir" not in score
    assert "pi:/srv/a" in sync_call and "--dry-run" not in sync_call
    assert "Book date 2026-12-27: new entry logged." in capsys.readouterr().out


@pytest.mark.parametrize("failing, expected", [(0, 1), (1, 2), (2, 3)])
def test_daily_stops_at_first_failure_with_its_exit_code(tmp_path: Path, failing: int, expected: int) -> None:
    steps = Steps(tmp_path, codes={ALL_STEPS[failing]: 7 + failing})
    assert _daily(tmp_path, steps) == 7 + failing
    assert len(steps.calls) == expected


def test_daily_sync_flags(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    steps = Steps(tmp_path)
    assert _daily(tmp_path, steps, "--no-sync") == 0
    assert steps.names == ALL_STEPS[:2]

    steps = Steps(tmp_path)
    assert _daily(tmp_path, steps, env={}) == 0
    assert steps.names == ALL_STEPS[:2]
    assert "CARRY_SYNC_TARGET is not set" in capsys.readouterr().out

    steps = Steps(tmp_path)
    assert _daily(tmp_path, steps, "--sync-dry-run") == 0
    assert "--dry-run" in steps.calls[-1]


def test_daily_says_when_data_is_not_published(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert _daily(tmp_path, Steps(tmp_path, as_of="2026-12-26", logs=False), "--no-sync") == 0
    out = capsys.readouterr().out
    assert "[NOT PUBLISHED YET] Book date is 2026-12-26" in out
    assert "nothing new logged" in out
