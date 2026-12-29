"""ExperimentSpec for edgar_diff_v2: three zero-parameter lexical trials."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from experiments.crypto_carry_v1.spec import _rank_zscore_by_timestamp
from experiments.edgar_diff_v1.spec import assemble_daily_panel
from experiments.edgar_diff_v2.fetch_data import ARTIFACTS_DIR, DATA_END, EXP_DIR, PANEL_START
from src.research.contract import ExperimentConfig

ROOT_DIR = EXP_DIR.parents[1]
ELIGIBLE_COL = "__eligible__"
MAX_STALE_DAYS = 130
HOLDOUT_START = "2025-11-01"
MIN_SECTOR_NAMES = 5
PANEL_FILE = "panel_1d.parquet"
SAME_SESSION_PANEL_FILE = "panel_same_session.parquet"

TRIALS: tuple[str, ...] = ("v1_breadth", "fulltext_yoy", "fulltext_yoy_sector")
PRIMARY_TRIAL = "fulltext_yoy"
SCORE_COLUMNS: dict[str, tuple[str, str]] = {
    "v1_breadth": ("breadth_tfidf", "breadth_risk"),
    "fulltext_yoy": ("yoy_tfidf", "yoy_risk"),
    "fulltext_yoy_sector": ("yoy_tfidf", "yoy_risk"),
}
_V1_NAMES = ("lex_tfidf_dist", "lex_risk_word_delta")  # The only names v1 assembly understands.


def in_head(path: Path, root_dir: Path = ROOT_DIR) -> bool:
    rel = path.relative_to(root_dir).as_posix()
    return subprocess.run(
        ["git", "cat-file", "-e", f"HEAD:{rel}"], cwd=root_dir, capture_output=True, check=False
    ).returncode == 0


def assert_exclusions_committed(exp_dir: Path = EXP_DIR, root_dir: Path = ROOT_DIR) -> None:
    """The exclusion list is optional, but once committed it cannot be edited or go missing."""
    path = exp_dir / "excluded_filings.csv"
    if path.exists() or in_head(path, root_dir):
        assert_committed([path], root_dir)


def assert_preregistered(exp_dir: Path = EXP_DIR, root_dir: Path = ROOT_DIR) -> None:
    """Refuse to evaluate unless the pre-registration files are committed and unmodified."""
    assert_committed([exp_dir / "HYPOTHESIS.md", exp_dir / "universe.csv"], root_dir)
    assert_exclusions_committed(exp_dir, root_dir)


def assert_committed(paths: list[Path], root_dir: Path = ROOT_DIR) -> None:
    def git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(["git", *args], cwd=root_dir, capture_output=True, text=True, check=False)

    for path in paths:
        rel = path.relative_to(root_dir).as_posix()
        if not path.exists():
            raise RuntimeError(f"Refusing to run: {rel} does not exist")
        status = git("status", "--porcelain", "--", rel)
        if not in_head(path, root_dir) or status.returncode != 0 or status.stdout.strip():
            raise RuntimeError(f"Refusing to run: {rel} must be committed and unmodified")


def shift_one_session(t_eff: pd.Series, trading_dates: pd.DatetimeIndex) -> pd.Series:
    """Move each t_eff to the next NYSE session; NaT stays NaT and the last session has no next."""
    sessions = pd.DatetimeIndex(pd.to_datetime(trading_dates, utc=True)).normalize().unique().sort_values()
    values = pd.to_datetime(t_eff, utc=True).dt.normalize()
    positions = sessions.searchsorted(values.fillna(sessions[-1]), side="right")
    shifted = pd.Series(pd.NaT, index=t_eff.index, dtype="datetime64[ns, UTC]")
    ok = values.notna().to_numpy() & (positions < len(sessions))
    shifted.loc[ok] = sessions[positions[ok]]
    return shifted


def assemble_panel(
    prices: pd.DataFrame,
    scores: pd.DataFrame,
    *,
    delay_sessions: bool = True,
) -> pd.DataFrame:
    """Daily panel with both score families; `delay_sessions` trades one session after t_eff."""
    trading_dates = pd.DatetimeIndex(sorted(pd.to_datetime(prices["timestamp"], utc=True).unique()))
    timed = scores.copy()
    if delay_sessions:
        timed["t_eff"] = shift_one_session(timed["t_eff"], trading_dates)

    panel: pd.DataFrame | None = None
    for family in ("breadth", "yoy"):
        columns = [f"{family}_tfidf", f"{family}_risk"]
        diffs = timed[["symbol", "t_eff", *columns]].rename(columns=dict(zip(columns, _V1_NAMES)))
        part = assemble_daily_panel(prices, diffs, max_stale_days=MAX_STALE_DAYS)
        part = part.rename(columns=dict(zip(_V1_NAMES, columns)))
        if panel is None:
            panel = part.drop(columns=["t_eff"], errors="ignore")
        else:
            panel = panel.merge(
                part[["timestamp", "symbol", *columns]], on=["timestamp", "symbol"], validate="one_to_one"
            )

    assert panel is not None
    sectors = scores.drop_duplicates("symbol").set_index("symbol")["sector"]
    panel["sector"] = panel["symbol"].map(sectors).fillna("Other")
    panel = panel.loc[panel["timestamp"] >= pd.Timestamp(PANEL_START, tz="UTC")]
    if (panel["timestamp"] > pd.Timestamp(DATA_END, tz="UTC")).any():
        raise ValueError(f"Panel contains rows after {DATA_END}")
    return panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)


def sector_rank_groups(panel: pd.DataFrame, eligible: pd.Series) -> pd.Series:
    """Ranking key per row: date and sector, pooling sectors with < 5 eligible names into Other."""
    dates = panel["timestamp"].astype(str)
    sector = panel["sector"].astype(str)
    counts = eligible.astype(int).groupby([dates, sector]).transform("sum")
    pooled = sector.where(counts >= MIN_SECTOR_NAMES, "Other")
    return dates + "|" + pooled


def centered_group_ranks(raw: pd.DataFrame, groups: pd.Series, eligible: pd.Series) -> pd.DataFrame:
    """Ranks within each group, scaled to (-1, 1) with mean zero whatever the group size.

    v1's rank/n scaling averages 1/n above zero, which would tilt small sectors towards the
    short side once groups of different sizes are compared.
    """
    values = raw.where(eligible)
    keys = groups.to_numpy()
    ranks = values.groupby(keys).rank(na_option="keep")
    counts = values.groupby(keys).transform("count")
    return ((ranks - 0.5) / counts - 0.5) * 2.0


def _build_synthetic_panel(n_days: int = 200) -> pd.DataFrame:
    """Offline random panel for --smoke and tests; 12 names in two sectors."""
    rng = np.random.default_rng(23)
    dates = pd.bdate_range("2025-01-02", periods=n_days, tz="UTC")
    frames: list[pd.DataFrame] = []
    for i in range(12):
        prices = 50.0 * np.exp(np.cumsum(rng.normal(0.0, 0.015, size=n_days)))
        fwd = np.full(n_days, np.nan)
        fwd[:-5] = prices[5:] / prices[:-5] - 1.0
        data: dict[str, Any] = {
            "timestamp": dates,
            "symbol": f"SYN{i:02d}",
            "sector": "Technology" if i < 6 else "Industrials",
            "close": prices,
            "quote_volume": rng.uniform(5e6, 5e7, size=n_days),
            "raw_vol_20d": rng.uniform(0.01, 0.03, size=n_days),
            "fwd_return": fwd,
        }
        for column in ("breadth_tfidf", "breadth_risk", "yoy_tfidf", "yoy_risk"):
            data[column] = rng.uniform(0.0, 1.0, size=n_days)
        frames.append(pd.DataFrame(data))
    panel = pd.concat(frames, ignore_index=True)
    return panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)


class EdgarDiffV2Spec:
    """Signed lexical composites: a filing that changed more ranks lower."""

    exp_id = "edgar_diff_v2"
    market = "stocks"
    # run_experiment.py would count 3 trials in the DSR instead of 9, so it must not merge.
    merge_script = "experiments/edgar_diff_v2/run_sweep.py"

    def __init__(
        self,
        artifacts_dir: Path = ARTIFACTS_DIR,
        *,
        require_prereg: bool = True,
        panel_file: str = PANEL_FILE,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.require_prereg = require_prereg
        self.panel_file = panel_file

    def default_configs(self, smoke: bool = False) -> list[ExperimentConfig]:
        timing: dict[str, Any] = (
            {"holdout_start": "2025-07-01", "purge_bars": 5, "embargo_bars": 5, "n_splits": 3,
             "rebalance_step": 5, "top_frac": 0.25}
            if smoke
            else {"holdout_start": HOLDOUT_START, "purge_bars": 22, "embargo_bars": 21, "n_splits": 5,
                  "rebalance_step": 21, "top_frac": 0.2}
        )
        return [
            ExperimentConfig(
                exp_id=self.exp_id,
                market=self.market,
                fee_bps=2.0,
                spread_bps=10.0,
                inverse_vol_col="raw_vol_20d",
                interval="1d",
                params={"name": trial, "variant": trial},
                **timing,
            )
            for trial in TRIALS
        ]

    def load_panel(self, config: ExperimentConfig, smoke: bool = False) -> pd.DataFrame:
        if smoke:
            return _build_synthetic_panel()
        # Checked here as well as in run_sweep so scripts/run_experiment.py cannot skip it.
        if self.require_prereg:
            assert_preregistered()
        path = self.artifacts_dir / self.panel_file
        if not path.exists():
            raise FileNotFoundError(f"No panel at {path}. Run experiments/edgar_diff_v2/run_sweep.py first.")
        panel = pd.read_parquet(path)
        panel["timestamp"] = pd.to_datetime(panel["timestamp"], utc=True)
        return panel.sort_values(["timestamp", "symbol"], kind="mergesort").reset_index(drop=True)

    def compute_features(self, panel: pd.DataFrame, config: ExperimentConfig) -> pd.DataFrame:
        trial = str(config.params["name"])
        raw = panel[list(SCORE_COLUMNS[trial])].astype(float).replace([np.inf, -np.inf], np.nan)
        eligible = raw.notna().any(axis=1) & panel["raw_vol_20d"].notna()
        if trial == "fulltext_yoy_sector":
            ranked = centered_group_ranks(raw, sector_rank_groups(panel, eligible), eligible)
        else:
            ranked = _rank_zscore_by_timestamp(raw, panel["timestamp"], eligible)
        ranked[ELIGIBLE_COL] = eligible.astype(np.float64)
        return ranked

    def fit_predict(
        self,
        train_X: pd.DataFrame,
        train_y: pd.Series,
        test_X: pd.DataFrame,
        config: ExperimentConfig,
    ) -> pd.Series:
        del train_X, train_y  # Zero-parameter pre-registered composite.
        columns = list(SCORE_COLUMNS[str(config.params["name"])])
        score = (-test_X[columns].fillna(0.0)).mean(axis=1)
        return score.where(test_X[ELIGIBLE_COL] > 0.5).rename("score")


def get_spec() -> EdgarDiffV2Spec:
    return EdgarDiffV2Spec()
