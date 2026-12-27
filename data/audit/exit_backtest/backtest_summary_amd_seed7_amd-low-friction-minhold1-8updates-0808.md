# ExitManager Backtest Summary

## AMD

### Val ranking (all configs)

| Config | Sharpe | MaxDD | CumRet | ExitRate | AvgHold | Trades | WinRate |
|--------|--------|-------|--------|----------|---------|--------|---------|
| trailing_8pct | 1.152 | -0.280 | 0.937 | 0.179 | 30.4 | 10 | 0.500 |
| trailing_10pct ← **selected** | 1.152 | -0.280 | 0.937 | 0.128 | 30.4 | 10 | 0.500 |
| time_10bars | 1.078 | -0.271 | 0.753 | 0.284 | 17.9 | 14 | 0.571 |
| no_exit | 0.864 | -0.389 | 0.667 | 0.000 | 434.0 | 1 | 1.000 |
| profit_take_2pct | 0.823 | -0.316 | 0.582 | 0.115 | 55.3 | 7 | 0.857 |
| profit_take_3pct | 0.823 | -0.316 | 0.582 | 0.105 | 55.3 | 7 | 0.857 |
| trailing_5pct | 0.814 | -0.365 | 0.518 | 0.264 | 31.3 | 9 | 0.444 |
| trailing_15pct | 0.735 | -0.332 | 0.480 | 0.101 | 60.5 | 6 | 0.500 |
| profit_take_15pct | 0.696 | -0.389 | 0.444 | 0.060 | 103.0 | 4 | 0.750 |
| profit_take_5pct | 0.670 | -0.388 | 0.414 | 0.103 | 102.8 | 4 | 0.750 |
| profit_take_8pct | 0.670 | -0.388 | 0.414 | 0.080 | 102.8 | 4 | 0.750 |
| profit_take_10pct | 0.670 | -0.388 | 0.414 | 0.073 | 102.8 | 4 | 0.750 |
| trailing_3pct | 0.639 | -0.381 | 0.348 | 0.337 | 20.6 | 14 | 0.286 |
| time_45bars | 0.619 | -0.438 | 0.347 | 0.128 | 49.9 | 7 | 0.429 |
| time_30bars | 0.564 | -0.409 | 0.283 | 0.135 | 36.4 | 8 | 0.500 |
| composite_wide | 0.561 | -0.430 | 0.278 | 0.287 | 28.9 | 10 | 0.400 |
| composite_nvda | 0.476 | -0.341 | 0.203 | 0.422 | 14.1 | 19 | 0.474 |
| time_20bars | 0.400 | -0.418 | 0.148 | 0.195 | 24.6 | 12 | 0.333 |

### Selected config: `trailing_10pct`

**Rationale:** Highest val Sharpe with exit_rate in [0.020, 0.15].

### Test split results

| Metric | Baseline | Best Config |
|--------|----------|-------------|
| sharpe | 0.986 | 1.559 |
| max_drawdown | -0.555 | -0.287 |
| cumulative_return | 0.835 | 2.237 |
| exit_rate | 0.000 | 0.160 |
| avg_hold_bars | 3.600 | 49.800 |
| trade_count | — | 5 |
| win_rate | 0.488 | 0.600 |

### Success criteria

- [PASS] Sharpe > no_exit baseline (0.986): PASS (actual=1.559, delta=+0.573)
- [PASS] MaxDD no worse than baseline-2pp (-0.575): PASS (actual=-0.287)
- [FAIL] exit_rate in [0.02, 0.15]:    FAIL (actual=0.160)
- [PASS] win_rate >= no_exit (0.488):  PASS (actual=0.600)

### Phase 3 recommendation

Wire `ExitManager(rule='trailing_stop', params={'stop_pct': 0.1})` into `backend/signals/agent.py` for `AMD`.

---
