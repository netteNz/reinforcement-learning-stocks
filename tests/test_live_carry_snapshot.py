"""Tests for scripts/live_carry_snapshot.py (funding reconstruction & offline oracle export)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments.crypto_carry_v1.spec import _build_synthetic_panel
from scripts.live_carry_snapshot import (
    LIVE_EXP_ID,
    generate_live_snapshot,
    parse_hyperliquid_meta_and_ctxs,
    reconstruct_funding_1d_from_1h_premium,
)


def test_reconstruct_funding_1d_from_1h_premium_twap_and_boundary() -> None:
    # Two full UTC days plus 16:00..23:00Z prior day so 00:00Z settlement on day 1 is complete.
    hours = pd.date_range("2026-12-20 16:00", periods=56, freq="1h", tz="UTC")
    # Constant mid-premium: 0.0002 -> interest clamp gives 0.0002 + (0.0001 - 0.0002) = 0.0001 (1 bp/8h).
    prem = pd.DataFrame({"timestamp": hours, "mid_premium": 0.0002})
    out = reconstruct_funding_1d_from_1h_premium(prem)

    d1 = pd.Timestamp("2026-12-21T00:00:00Z")
    d2 = pd.Timestamp("2026-12-22T00:00:00Z")
    by_ts = out.set_index("timestamp")
    # Three 8h settlements (00:00, 08:00, 16:00) on day 1 = 3 * 0.0001 = 0.0003.
    assert by_ts.loc[d1, "funding_1d"] == pytest.approx(0.0003, abs=1e-12)
    # fwd_funding_1d(D1) covers (D2 00:00, D3 00:00] -> D2 08:00, 16:00, and D3 00:00 = 3 * 0.0001.
    assert by_ts.loc[d1, "fwd_funding_1d"] == pytest.approx(0.0003, abs=1e-12)
    assert by_ts.loc[d2, "funding_1d"] == pytest.approx(0.0003, abs=1e-12)


def test_parse_hyperliquid_meta_and_ctxs_filters_delisted() -> None:
    payload = [
        {
            "universe": [
                {"name": "BTC", "isDelisted": False},
                {"name": "SOL", "isDelisted": False},
                {"name": "OLD", "isDelisted": True},
                {"name": "ZERO", "isDelisted": False},
            ]
        },
        [
            {"markPx": "90000.5", "oraclePx": "90000.0", "funding": "0.0000125", "dayNtlVlm": "500000000", "openInterest": "1000"},
            {"markPx": "180.25", "oraclePx": "180.2", "funding": "-0.00001", "dayNtlVlm": "200000000", "openInterest": "50000"},
            {"markPx": "1.0", "oraclePx": "1.0", "funding": "0.0", "dayNtlVlm": "100", "openInterest": "1"},
            {"markPx": "0.0", "oraclePx": "0.0", "funding": "0.0", "dayNtlVlm": "0", "openInterest": "0"},
        ],
    ]
    active = parse_hyperliquid_meta_and_ctxs(payload)
    assert set(active.keys()) == {"BTC-USD", "SOL-USD"}
    assert active["BTC-USD"]["hl_mark_px"] == pytest.approx(90000.5)
    assert active["SOL-USD"]["hl_funding_1h"] == pytest.approx(-0.00001)


def test_generate_live_snapshot_offline_end_to_end(tmp_path: Path) -> None:
    panel = _build_synthetic_panel(n_days=90)
    out_dir = tmp_path / "dashboard_signals"
    out_dir.mkdir(parents=True)
    paper_log = tmp_path / "paper_logs" / "hyperliquid_carry_v1.jsonl"

    # Seed stale delisted crypto file, old rankings file, and unrelated stock file.
    (out_dir / "luna-usd_signals.json").write_text("{}", encoding="utf-8")
    (out_dir / "rankings_crypto_carry_v2.json").write_text("{}", encoding="utf-8")
    (out_dir / "nvda_signals.json").write_text('{"symbol":"NVDA"}', encoding="utf-8")

    # Active HL subset excludes a few coins to verify filtering & stale cleanup.
    hl_active = {
        sym: {
            "hl_coin": sym.replace("-USD", ""),
            "hl_mark_px": 123.45,
            "hl_oracle_px": 123.40,
            "hl_funding_1h": 0.0000125,
            "hl_day_ntl_vlm": 10_000_000.0,
        }
        for sym in sorted(panel["symbol"].unique())
        if sym != "NEAR-USD"
    }

    summary = generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        out_dir=out_dir,
        paper_log_path=paper_log,
        export_bars=30,
        clean_stale=True,
        leaderboard_path=tmp_path / "missing_leaderboard.csv",
    )

    # Stale crypto & old rankings removed; stock file preserved.
    assert not (out_dir / "luna-usd_signals.json").exists()
    assert not (out_dir / "rankings_crypto_carry_v2.json").exists()
    assert (out_dir / "nvda_signals.json").exists()
    assert not (out_dir / "near-usd_signals.json").exists()

    latest_path = out_dir / "rankings_latest.json"
    exp_path = out_dir / f"rankings_{LIVE_EXP_ID}.json"
    assert latest_path.exists() and exp_path.exists()

    rankings = json.loads(latest_path.read_text(encoding="utf-8"))
    assert rankings["schema_version"] == 2
    assert rankings["exp_id"] == LIVE_EXP_ID
    assert rankings["venue"] == "hyperliquid"
    assert rankings["production_ready"] is False
    assert rankings["gross_leverage"] > 0.0
    assert any(r["action"] == 1 for r in rankings["rankings"])
    assert any(r["action"] == -1 for r in rankings["rankings"])

    # Paper log upsert must be idempotent when re-run on the same as_of_utc.
    assert paper_log.exists()
    lines_first = [ln for ln in paper_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines_first) == 1

    generate_live_snapshot(
        panel_df=panel,
        hl_active=hl_active,
        out_dir=out_dir,
        paper_log_path=paper_log,
        export_bars=30,
        clean_stale=True,
        leaderboard_path=tmp_path / "missing_leaderboard.csv",
    )
    lines_second = [ln for ln in paper_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines_second) == 1
    assert summary["n_tradable_coins"] == len(hl_active)

    btc_sig = json.loads((out_dir / "btc-usd_signals.json").read_text(encoding="utf-8"))
    assert btc_sig["schema_version"] == 2
    assert btc_sig["production_ready"] is False
    assert len(btc_sig["signals"]) == 30
