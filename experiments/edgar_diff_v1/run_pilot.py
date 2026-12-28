"""CLI orchestrator for the local Track 2 edgar_diff_v1 pilot.

Runs strictly sequentially so GPU VRAM stays bounded on 16 GB RTX 5070 Ti:
  1. Fetch EDGAR + prices -> artifacts/filing_diffs.parquet, artifacts/prices_1d.parquet
  2. Layer 1 lexical scoring (CPU)
  3. Layer 2 FinBERT bf16 scoring -> releases GPU VRAM completely in finally:
  4. Layer 3 llama-server JSON scoring (optionally auto-spawning and killing tree)
  5. Merge scores -> artifacts/scored_diffs.parquet, artifacts/panel_1d.parquet
  6. Purged walk-forward sweep with holdout vault LOCKED (unlock_holdout=False)
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from experiments.edgar_diff_v1.fetch_data import ARTIFACTS_DIR, run_fetch
from experiments.edgar_diff_v1.scorers import score_finbert, score_lexical, score_llm
from experiments.edgar_diff_v1.spec import assemble_daily_panel, estimate_capacity_impact, get_spec
from experiments.edgar_diff_v1.universe import get_universe
from src.research.display import render_leaderboard
from src.research.runner import merge_shards, run_worker

EXP_DIR = Path(__file__).resolve().parent


def _parse_host_port(llama_url: str) -> tuple[str, int]:
    parsed = urlparse(llama_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 8080)
    return host, int(port)


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    if os.name == "nt":
        # llama-server spawns child worker processes on Windows; /T tears down the whole tree.
        subprocess.run(
            ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            check=False,
        )
    else:
        proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def _wait_for_llama(proc: subprocess.Popen[bytes], base_url: str, timeout_s: float = 45.0) -> None:
    models_url = f"{base_url.rstrip('/')}/v1/models"
    deadline = time.monotonic() + timeout_s
    with httpx.Client(timeout=3.0) as client:
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server exited early with code {proc.returncode}")
            try:
                resp = client.get(models_url)
                if resp.status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            time.sleep(1.0)
    raise TimeoutError(f"llama-server did not respond at {models_url} within {timeout_s:.0f}s")


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp_path, index=False)
    os.replace(tmp_path, path)
    return path


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run local edgar_diff_v1 pilot pipeline.")
    parser.add_argument("--universe-size", type=int, default=25)
    parser.add_argument("--tickers", default=None, help="Comma-separated ticker override.")
    parser.add_argument("--max-filings", type=int, default=None)
    parser.add_argument("--start", default="2019-07-01")
    parser.add_argument("--end", default="2026-11-30")
    parser.add_argument("--skip-fetch", action="store_true")
    parser.add_argument("--skip-finbert", action="store_true")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--auto-llama", action="store_true")
    parser.add_argument("--llama-url", default="http://127.0.0.1:8080")
    parser.add_argument("--llama-bin", default=r"E:\llm-models\tools\llama.cpp\llama-server.exe")
    parser.add_argument("--llama-preset", default=r"E:\llm-models\scripts\models-preset.ini")
    parser.add_argument("--model", default="gemma-4-12b-abliterated")
    parser.add_argument("--no-sweep", action="store_true")
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    tickers = (
        [t.strip().upper() for t in args.tickers.split(",") if t.strip()]
        if args.tickers
        else list(get_universe(args.universe_size))
    )

    prices_path = ARTIFACTS_DIR / "prices_1d.parquet"
    diffs_path = ARTIFACTS_DIR / "filing_diffs.parquet"
    finbert_path = ARTIFACTS_DIR / "finbert_scores.parquet"
    llm_path = ARTIFACTS_DIR / "llm_scores.jsonl"
    scored_diffs_path = ARTIFACTS_DIR / "scored_diffs.parquet"
    panel_path = ARTIFACTS_DIR / "panel_1d.parquet"

    if not args.skip_fetch:
        prices_df, diffs_df = run_fetch(
            tickers=tickers,
            start=args.start,
            end=args.end,
            max_filings=args.max_filings,
            artifacts_dir=ARTIFACTS_DIR,
        )
    else:
        prices_df = pd.read_parquet(prices_path)
        diffs_df = pd.read_parquet(diffs_path)

    if diffs_df.empty:
        print("No filing diff pairs found; exiting before scoring.")
        return

    # 2. Layer 1 lexical baseline (CPU).
    lex_df = score_lexical(diffs_df)
    scored = diffs_df.merge(lex_df, on="accession", how="left")

    # 3. Layer 2 FinBERT (bf16 on CUDA); VRAM released in score_finbert finally block.
    if not args.skip_finbert:
        fb_df = score_finbert(diffs_df, out_path=finbert_path)
        scored = scored.merge(fb_df, on="accession", how="left")

    # 4. Layer 3 local LLM (llama-server router).
    if not args.skip_llm:
        llama_proc: subprocess.Popen[bytes] | None = None
        log_fh = None
        try:
            if args.auto_llama:
                host, port = _parse_host_port(args.llama_url)
                log_path = ARTIFACTS_DIR / "llama_server.log"
                log_fh = open(log_path, "ab")
                cmd = [
                    args.llama_bin,
                    "--models-preset",
                    args.llama_preset,
                    "--models-max",
                    "1",
                    "--host",
                    host,
                    "--port",
                    str(port),
                ]
                llama_proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT)
                _wait_for_llama(llama_proc, args.llama_url, timeout_s=45.0)

            llm_df = score_llm(
                diffs_df,
                out_jsonl=llm_path,
                base_url=args.llama_url,
                model=args.model,
            )
            if not llm_df.empty:
                scored = scored.merge(llm_df, on="accession", how="left")
        finally:
            if llama_proc is not None:
                _kill_process_tree(llama_proc)
            if log_fh is not None:
                log_fh.close()

    # 5. Persist scored diffs and causally aligned daily panel.
    _atomic_write_parquet(scored, scored_diffs_path)
    panel_df = assemble_daily_panel(prices_df, scored)
    _atomic_write_parquet(panel_df, panel_path)

    cap = estimate_capacity_impact(panel_df)
    print(
        f"Saved {len(scored)} scored diffs & {len(panel_df)} panel rows | "
        f"AC impact@100k={cap['mean_cost_bps']:.2f}bps (p95={cap['p95_cost_bps']:.2f}bps)"
    )

    # 6. Purged walk-forward sweep with holdout vault strictly LOCKED.
    if not args.no_sweep:
        spec = get_spec()
        run_worker(spec, EXP_DIR, worker_id=0, num_workers=1, smoke=False, unlock_holdout=False)
        merged = merge_shards(EXP_DIR)
        render_leaderboard(merged)


if __name__ == "__main__":
    main()
