# ExitManager Backtest Summary

## AMD

**Checkpoint:** seeds=[21], run_labels_by_seed={21: 'amd-netcost-visible-1209'}, cache=`tech_training_data_amd_stationary.parquet` (mtime 2026-08-27T05:11:23.323639631), AC impact: alpha=0.1, beta=0.1, realistic_execution: True

### Val ranking (all configs)

| Config | Sharpe | MaxDD | CumRet | ExitRate | AvgHold | Trades | WinRate |
|--------|--------|-------|--------|----------|---------|--------|---------|
| trailing_8pct ← **selected** | 1.085 | -0.423 | 0.912 | 0.069 | 12.8 | 27 | 0.481 |
| profit_take_15pct | 0.960 | -0.390 | 0.795 | 0.023 | 52.5 | 8 | 0.750 |
| time_45bars | 0.950 | -0.390 | 0.771 | 0.036 | 28.9 | 14 | 0.500 |
| no_exit | 0.932 | -0.390 | 0.762 | 0.000 | 143.3 | 3 | 0.667 |
| trailing_10pct | 0.916 | -0.348 | 0.673 | 0.064 | 17.1 | 21 | 0.476 |
| profit_take_10pct | 0.884 | -0.391 | 0.689 | 0.027 | 46.4 | 9 | 0.778 |
| profit_take_8pct | 0.876 | -0.389 | 0.676 | 0.032 | 37.6 | 11 | 0.818 |
| composite_wide | 0.858 | -0.356 | 0.603 | 0.105 | 10.7 | 32 | 0.500 |
| trailing_15pct | 0.820 | -0.360 | 0.580 | 0.036 | 23.4 | 16 | 0.562 |
| time_20bars | 0.806 | -0.386 | 0.560 | 0.078 | 17.7 | 21 | 0.524 |
| profit_take_5pct | 0.803 | -0.389 | 0.574 | 0.041 | 34.3 | 12 | 0.750 |
| composite_nvda | 0.657 | -0.412 | 0.359 | 0.201 | 4.8 | 58 | 0.517 |
| profit_take_3pct | 0.640 | -0.377 | 0.378 | 0.050 | 25.1 | 16 | 0.750 |
| profit_take_2pct | 0.548 | -0.355 | 0.281 | 0.069 | 17.9 | 21 | 0.667 |
| time_30bars | 0.540 | -0.379 | 0.275 | 0.050 | 19.2 | 19 | 0.474 |
| time_10bars | 0.502 | -0.382 | 0.236 | 0.132 | 10.1 | 33 | 0.576 |
| trailing_5pct | 0.493 | -0.367 | 0.224 | 0.130 | 7.5 | 40 | 0.375 |
| trailing_3pct | 0.205 | -0.410 | 0.015 | 0.167 | 5.8 | 48 | 0.354 |

### Selected config: `trailing_8pct`

**Rationale:** Highest val Sharpe with exit_rate in [0.020, 0.15].

### Test split results

| Metric | Baseline | Best Config |
|--------|----------|-------------|
| sharpe | 0.986 | 0.992 |
| max_drawdown | -0.555 | -0.453 |
| cumulative_return | 0.835 | 0.987 |
| exit_rate | 0.000 | 0.109 |
| avg_hold_bars | 3.600 | 10.880 |
| trade_count | — | 32 |
| win_rate | 0.488 | 0.375 |

### Success criteria

- [PASS] Sharpe > no_exit baseline (0.986): PASS (actual=0.992, delta=+0.006)
- [PASS] MaxDD no worse than baseline-2pp (-0.575): PASS (actual=-0.453)
- [PASS] exit_rate in [0.02, 0.15]:    PASS (actual=0.109)
- [FAIL] win_rate >= no_exit (0.488):  FAIL (actual=0.375)

### Phase 3 recommendation

Wire `ExitManager(rule='trailing_stop', params={'stop_pct': 0.08})` into `backend/signals/agent.py` for `AMD`.

---
