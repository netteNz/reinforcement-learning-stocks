# Data Integrity Check (2026-08-07)

Checked 30 parquet cache file(s) under `data/` via `scripts/check_data_integrity.py`: 0 PASS, 30 WARN, 0 FAIL.

| File | Status | Rows | Date range | Issues |
|------|--------|------|------------|--------|
| tech_training_data.parquet | WARN | 2072 | 2018-01-02 00:00:00..2026-03-31 00:00:00 | data is 129 day(s) stale (latest row 2026-03-31) |
| tech_training_data_aapl.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_aapl_stationary.parquet | WARN | 2074 | 2018-01-02 00:00:00..2026-04-02 00:00:00 | data is 127 day(s) stale (latest row 2026-04-02) |
| tech_training_data_alab.parquet | WARN | 531 | 2024-03-20 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_alab_stationary.parquet | WARN | 531 | 2024-03-20 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_amd.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | 1 single-day RawClose move(s) exceeding 50% (max 52.3%); data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_amd_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | 1 single-day RawClose move(s) exceeding 50% (max 52.3%); data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_amzn.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_amzn_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_avgo.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_googl.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_googl_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_intc.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_intc_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_meta.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_meta_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_mrvl.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_mrvl_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_msft.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_msft_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_mu_stationary.parquet | WARN | 2851 | 2015-01-02 00:00:00..2026-05-05 00:00:00 | data is 94 day(s) stale (latest row 2026-05-05) |
| tech_training_data_nvda.parquet | WARN | 2847 | 2015-01-02 00:00:00..2026-04-29 00:00:00 | data is 100 day(s) stale (latest row 2026-04-29) |
| tech_training_data_nvda_5m_stationary.parquet | WARN | 3042 | 2026-02-17 09:30:00..2026-04-13 15:55:00 | largest gap between consecutive rows is 4 day(s); data is 116 day(s) stale (latest row 2026-04-13) |
| tech_training_data_nvda_stationary.parquet | WARN | 2848 | 2015-01-02 00:00:00..2026-04-30 00:00:00 | data is 99 day(s) stale (latest row 2026-04-30) |
| tech_training_data_riot_stationary.parquet | WARN | 2074 | 2018-01-02 00:00:00..2026-04-02 00:00:00 | data is 127 day(s) stale (latest row 2026-04-02) |
| tech_training_data_stationary.parquet | WARN | 2071 | 2018-01-02 00:00:00..2026-03-30 00:00:00 | data is 130 day(s) stale (latest row 2026-03-30) |
| tech_training_data_tsla.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_tsla_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_tsm.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |
| tech_training_data_tsm_stationary.parquet | WARN | 2849 | 2015-01-02 00:00:00..2026-05-01 00:00:00 | data is 98 day(s) stale (latest row 2026-05-01) |

## Cross-file consistency (13 ticker pair(s): 10 PASS, 3 WARN, 0 FAIL)

| Ticker | Raw file | Stationary file | Status | Overlap rows | Notes |
|--------|----------|------------------|--------|---------------|-------|
| default | tech_training_data.parquet | tech_training_data_stationary.parquet | WARN | 2071 | date coverage differs: 1 date(s) only in raw, 0 only in stationary |
| aapl | tech_training_data_aapl.parquet | tech_training_data_aapl_stationary.parquet | WARN | 2074 | date coverage differs: 775 date(s) only in raw, 0 only in stationary |
| alab | tech_training_data_alab.parquet | tech_training_data_alab_stationary.parquet | PASS | 531 | - |
| amd | tech_training_data_amd.parquet | tech_training_data_amd_stationary.parquet | PASS | 2849 | - |
| amzn | tech_training_data_amzn.parquet | tech_training_data_amzn_stationary.parquet | PASS | 2849 | - |
| googl | tech_training_data_googl.parquet | tech_training_data_googl_stationary.parquet | PASS | 2849 | - |
| intc | tech_training_data_intc.parquet | tech_training_data_intc_stationary.parquet | PASS | 2849 | - |
| meta | tech_training_data_meta.parquet | tech_training_data_meta_stationary.parquet | PASS | 2849 | - |
| mrvl | tech_training_data_mrvl.parquet | tech_training_data_mrvl_stationary.parquet | PASS | 2849 | - |
| msft | tech_training_data_msft.parquet | tech_training_data_msft_stationary.parquet | PASS | 2849 | - |
| nvda | tech_training_data_nvda.parquet | tech_training_data_nvda_stationary.parquet | WARN | 2847 | date coverage differs: 0 date(s) only in raw, 1 only in stationary |
| tsla | tech_training_data_tsla.parquet | tech_training_data_tsla_stationary.parquet | PASS | 2849 | - |
| tsm | tech_training_data_tsm.parquet | tech_training_data_tsm_stationary.parquet | PASS | 2849 | - |
