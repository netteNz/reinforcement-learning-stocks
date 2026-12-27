# ExitManager Backtest Summary

## AMD

**Checkpoint:** seeds=[21], run_labels_by_seed={21: 'amd-netcost-visible-1209'}, cache=`tech_training_data_amd_stationary.parquet` (mtime 2026-08-27T05:11:23.323639631), AC impact: alpha=0.1, beta=0.1, realistic_execution: True

### Selected config: `no_exit`

**Rationale:** Highest val Sharpe with exit_rate in [0.020, 0.15].

### Test split results

| Metric | Baseline | Best Config |
|--------|----------|-------------|
| sharpe | 0.986 | 1.415 |
| max_drawdown | -0.555 | -0.456 |
| cumulative_return | 0.835 | 2.453 |
| exit_rate | 0.000 | 0.000 |
| avg_hold_bars | 3.600 | 437.000 |
| trade_count | — | 1 |
| win_rate | 0.488 | 1.000 |

### Success criteria

- [PASS] Sharpe > no_exit baseline (0.986): PASS (actual=1.415, delta=+0.429)
- [PASS] MaxDD no worse than baseline-2pp (-0.575): PASS (actual=-0.456)
- [FAIL] exit_rate in [0.02, 0.15]:    FAIL (actual=0.000)
- [PASS] win_rate >= no_exit (0.488):  PASS (actual=1.000)

---
