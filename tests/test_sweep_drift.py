import pandas as pd

from src.sweep_drift import compare_all, compute_seed_deltas, select_baseline_rows, select_new_rows


def _row(ticker: str, seed: int, run_label: str, sharpe: float, alpha: float, accuracy: float, win_rate: float, trade_rate: float) -> dict:
    return {
        "ticker": ticker,
        "seed": seed,
        "run_label": run_label,
        "test_sharpe_ratio": sharpe,
        "test_alpha_vs_qqq": alpha,
        "test_actionable_accuracy": accuracy,
        "test_trade_win_rate": win_rate,
        "test_trade_rate": trade_rate,
    }


def test_select_baseline_rows_prefers_non_collapsed_over_later_collapsed_row() -> None:
    # Mirrors the real MU shape: a good early row, then a later collapsed duplicate for the same seed.
    df = pd.DataFrame(
        [
            _row("MU", 3, "mu-phase1-baseline", 1.77, 3.07, 0.55, 0.55, 1.0),
            _row("MU", 3, "mu-phase1-baseline", 0.0, -0.42, 0.0, 0.0, 0.0),
        ]
    )

    baseline = select_baseline_rows(df, "mu", "mu-phase1-baseline", [3])

    assert len(baseline) == 1
    assert baseline.iloc[0]["test_sharpe_ratio"] == 1.77


def test_select_baseline_rows_falls_back_to_collapsed_when_no_good_row_exists() -> None:
    # Mirrors AMD: every historical row for the seed is collapsed.
    df = pd.DataFrame([_row("AMD", 21, "amd-masked-ppo-v1-low-friction", 0.0, -0.42, 0.0, 0.0, 0.0)])

    baseline = select_baseline_rows(df, "amd", "amd-masked-ppo-v1-low-friction", [21])

    assert len(baseline) == 1
    assert baseline.iloc[0]["test_sharpe_ratio"] == 0.0


def test_select_baseline_rows_skips_missing_seeds() -> None:
    df = pd.DataFrame([_row("NVDA", 3, "nvda-label", 2.0, 0.1, 0.56, 0.55, 0.6)])

    baseline = select_baseline_rows(df, "nvda", "nvda-label", [3, 13])

    assert list(baseline["seed"]) == [3]


def test_select_new_rows_takes_last_row_per_seed() -> None:
    df = pd.DataFrame(
        [
            _row("NVDA", 3, "nvda-label-refresh", 1.0, 0.05, 0.55, 0.54, 0.5),
            _row("NVDA", 3, "nvda-label-refresh", 1.5, 0.08, 0.57, 0.56, 0.6),
        ]
    )

    new = select_new_rows(df, "nvda", "nvda-label-refresh", [3])

    assert len(new) == 1
    assert new.iloc[0]["test_sharpe_ratio"] == 1.5


def test_compute_seed_deltas_matches_on_seed_and_computes_delta() -> None:
    baseline = pd.DataFrame([_row("NVDA", 3, "l", 2.0, 0.1, 0.56, 0.55, 0.6)])
    new = pd.DataFrame([_row("NVDA", 3, "l-refresh", 1.5, 0.05, 0.54, 0.53, 0.5)])

    deltas = compute_seed_deltas(baseline, new)

    assert len(deltas) == 1
    row = deltas.iloc[0]
    assert row["test_sharpe_ratio_baseline"] == 2.0
    assert row["test_sharpe_ratio_new"] == 1.5
    assert row["test_sharpe_ratio_delta"] == -0.5


def test_compute_seed_deltas_empty_when_no_overlap() -> None:
    baseline = pd.DataFrame([_row("NVDA", 3, "l", 2.0, 0.1, 0.56, 0.55, 0.6)])
    new = pd.DataFrame([_row("NVDA", 13, "l-refresh", 1.5, 0.05, 0.54, 0.53, 0.5)])

    deltas = compute_seed_deltas(baseline, new)

    assert deltas.empty


def test_compare_all_reports_missing_ticker_config() -> None:
    ensemble_config = {"nvda": {"active_seeds": [3], "run_label": "nvda-label"}}
    baseline = pd.DataFrame([_row("NVDA", 3, "nvda-label", 2.0, 0.1, 0.56, 0.55, 0.6)])
    new = pd.DataFrame([_row("NVDA", 3, "nvda-label-refresh-x", 1.8, 0.09, 0.55, 0.54, 0.58)])

    results = compare_all(ensemble_config, baseline, new, ["nvda", "amd"], "-refresh-x")

    nvda_result = next(r for r in results if r["ticker"] == "NVDA")
    amd_result = next(r for r in results if r["ticker"] == "AMD")
    assert nvda_result["matched_seeds"] == [3]
    assert "error" in amd_result
