## Context Map: Almgren-Chriss Market-Impact Cost Model

### Files to Modify

| File | Purpose | Changes Needed |
|------|---------|----------------|
| [src/trading_env.py](src/trading_env.py) `PositionManager.__init__` (L11-17) | Cost-model params | Add `adv_window`/ADV source, `sigma_source` (link to `RelATR`), `impact_decay_halflife`; keep existing flat params as fallback for the zero-cost test path |
| [src/trading_env.py](src/trading_env.py) `PositionManager.step()` (L28-90) | Core cost computation | Replace flat `impact = spread_bps*1e-4*0.5 + slippage_bps*1e-4` (L46-56) with AC formula: permanent impact = `0.5 * alpha * sigma * (x/V) * abs(x) * P`, half-spread = `epsilon * abs(x) * P`, temporary impact = `beta * sigma * (x/V) * abs(x) * P`; needs `abs(delta_shares)/ADV` and `sigma` passed in — neither currently available inside this class. **Debounce interaction**: the existing 5% weight-shift debounce (L32-33) combined with `max_weight_delta_per_step=0.10` means executed trades live in a narrow ~[0.05, 0.10] weight band, so participation-rate variance per ticker will be small and the nonlinear AC terms will behave nearly linearly in practice. Still worth it for cross-ticker realism (MU's ~100% trade rate especially), but expect modest within-ticker behavioral change — this is part of the argument for eval-first rollout (Phase B) over retraining |
| [src/trading_env.py](src/trading_env.py) `PositionManager` state | Permanent impact decay | Add persistent state (e.g. `self.price_impact_offset`) with exponential decay `ΔP_t = ΔP_{t-1}(1-λ)`, 5-day half-life — currently no such state exists. **Must be cleared on episode reset** (wherever `PositionManager`'s reset path lives) or impact bleeds across episodes; add a boundary test for decay-to-zero and reset behavior in `test_position_manager_cost.py` |
| [src/trading_env.py](src/trading_env.py) `TradingEnv.__init__`/`step()` (L194-262, L396-526) | Plumb volume/vol into PM | Pass ADV and `RelATR` into `self.pm.step()` call at L449; extend `info` dict (L499-526) with `execution_permanent_impact`/`execution_temporary_impact` for logging. **ADV must be a trailing rolling mean ending at T-1** (e.g. `RawVolume.rolling(adv_window).mean().shift(1)`), not current-bar volume — under `next_bar` execution, bar T's full volume isn't known at execution time, and using it would reintroduce the exact look-ahead class `test_reward_no_lookahead.py` exists to catch (that test currently only checks reward-side leakage, not cost-side — add a cost-side assertion there) |
| [src/market_data.py](src/market_data.py) `parse_and_normalize_ohlcv`/`build_training_frame` (L279-333) | Preserve raw volume | Add a `RawVolume` column alongside existing `RawClose` (L327) — currently raw Volume is discarded after log-diff transform (L298-304), so participation rate can't be computed today. **Requires a cache-rebuild step**: every `data/tech_training_data_<ticker>.parquet` and `_stationary.parquet` cache is stale once this column is added — same failure class as the AMD stale-cache incident. Add a schema check that fails loudly if `RawVolume` is absent from a loaded cache, rather than silently NaN-ing the participation rate downstream |
| [src/experiments.py](src/experiments.py) CLI flags (L940-966) | New cost-model flags | Add `--impact-alpha`, `--impact-beta`, `--adv-window`, `--impact-decay-halflife` alongside existing `--transaction-cost-rate`/`--spread-bps`/`--slippage-bps`; thread through env_kwargs dicts at L325-342, L640-646, L825-842. **Deferred to Phase C** (see Scope Phasing below) |
| [scripts/backtest_exit_rules.py](scripts/backtest_exit_rules.py) `_run_one_config()` (L335-374) | Realistic-friction eval | This is the primary post-hoc evaluation entry point (docstring L348-354 says friction is intentionally decoupled from training-time friction) — swap hardcoded flat params (L364-367) for the new AC model params. **This is Phase B** — the eval-only integration point, pulls in `RawVolume`/cache work but only for eval frames |

### Dependencies (may need updates)

| File | Relationship |
|------|--------------|
| [src/feature_engineering.py](src/feature_engineering.py) `RelATR` (L101-110) | Reusable as `sigma` in the AC formula — no change needed, just wire it through |
| [src/trading_env.py](src/trading_env.py) `RewardEvaluator.calculate` (L93-181) | Turnover/hold penalty use `weight_change`, independent of $ cost — likely untouched, but worth confirming reward doesn't double-penalize once real impact cost is reflected in `portfolio_return` |
| [src/trading_env.py](src/trading_env.py) `reward_ignore_transaction_cost` add-back (L465-470) | **Incomplete under AC**: currently adds back `execution_fee + trade_penalty_paid` only. If permanent/temporary impact are reflected in `portfolio_return` via execution price rather than as explicit fees, this flag no longer fully neutralizes cost — it becomes a partial toggle. Either thread the new impact components through the add-back, or explicitly document that the flag only covers explicit fees, not price impact. Same root issue as the `RewardEvaluator` double-penalize concern above, viewed from the opposite direction |
| [src/experiments.py](src/experiments.py) L706-707 | Existing "zero-cost training" special case (`transaction_cost_rate=0.0`) — must keep working if new model defaults to disabled |
| [staging/models/ensemble_config.json](staging/models/ensemble_config.json) | No schema changes needed — confirmed no cost-model fields hardcoded here, but MU's "100% trade rate" entry is the specific config that will need re-validation once real impact costs are applied |
| [scripts/evaluate_sweep.py](scripts/evaluate_sweep.py) Gate 5/6 (L62, L69/78/154-170) | Not edited directly — but Gate 5 (return CV) and Gate 6 (trade rate 0.40-0.80) will shift once upstream leaderboard CSVs are regenerated under the new cost model |

### Test Files

| Test | Coverage | Impact |
|------|----------|--------|
| [tests/test_reward_no_lookahead.py](tests/test_reward_no_lookahead.py) (L38,41,167,170) | Zeroes `transaction_cost_rate` to isolate lookahead check | Must keep a true zero-cost path working |
| [tests/test_e2e_reward_fix.py](tests/test_e2e_reward_fix.py) (L22,44,47) | Full pipeline smoke test with flat cost | Update expected values if defaults change |
| [tests/test_weight_delta_cap.py](tests/test_weight_delta_cap.py) (L26,44) | Isolates weight-cap mechanic from cost | Keep zero-cost isolation intact |
| [tests/test_diagnose_seed_collapse.py](tests/test_diagnose_seed_collapse.py) `test_build_env_kwargs_casts_bools_and_ints` (L66-77) | Type-casting pattern for env kwargs | New kwargs (`adv_window`, `impact_decay_halflife`, etc.) must follow same cast/validation pattern |
| **New: `tests/test_position_manager_cost.py`** | Gap — no dedicated test for `PositionManager.step()` fee/impact math exists today | Net-new file needed. Must cover: participation-rate boundaries (min/max), permanent-impact decay-to-zero over the 5-day half-life, state reset on episode boundary, and the zero-cost path (`alpha=beta=0` reduces to current flat-fee behavior) |

### Reference Patterns

| File | Pattern |
|------|---------|
| [tests/test_diagnose_seed_collapse.py](tests/test_diagnose_seed_collapse.py) | How new env kwargs get cast/validated — follow for new AC params |
| [src/feature_engineering.py](src/feature_engineering.py) `RelATR`/`BB_Width` (L101-117) | Existing volatility calc pattern — reuse rather than reinvent sigma |
| [scripts/backtest_exit_rules.py](scripts/backtest_exit_rules.py) docstring (L348-354) | Precedent for decoupling training-time friction from evaluation-time friction — same philosophy applies to a realistic-cost eval mode |

### Scope Phasing

Rather than "formula first, plumbing deferred," the work splits into three phases that front-load the decision-relevant output and defer the highest-blast-radius change until it's shown to be warranted:

- **Phase A — pure cost function.** Implement the AC formula (permanent + half-spread + temporary impact, decay) as a standalone function: participation rate + sigma in, cost components out. No env changes. New `tests/test_position_manager_cost.py` covers boundaries, decay-to-zero, reset, and the zero-cost path.
- **Phase B — eval-only integration.** Wire the Phase A function into [scripts/backtest_exit_rules.py](scripts/backtest_exit_rules.py) `_run_one_config()` (L335-374) only, replacing the hardcoded flat friction params (L364-367). This pulls in the `RawVolume` column + cache-rebuild work, but scoped to eval frames only — training is untouched. This phase directly answers whether NVDA/AMD/MU champions survive realistic impact, and gives predefined go/no-go criteria for whether `ensemble_config.json`'s `production_ready` flags (especially MU, ~100% trade rate) hold up.
- **Phase C — training-side integration.** Add the `--impact-alpha`/`--impact-beta`/`--adv-window`/`--impact-decay-halflife` CLI flags to [src/experiments.py](src/experiments.py) and re-sweep, only if Phase B shows champions are materially mispriced under flat training-time costs. This is the phase that touches training env kwargs, triggers leaderboard regeneration, and shifts Gate 5/6 thresholds — deferred until justified.

### Risk Assessment
- [x] Breaking changes to public API — `PositionManager.step()` signature changes (needs ADV + sigma args); all call sites (`TradingEnv.step()` L449, and any direct test instantiation) need updating
- [ ] Database migrations needed — N/A
- [x] Configuration changes required — new CLI flags in `experiments.py`; `RawVolume` column added to `market_data.py` output schema (additive, non-breaking to existing consumers)
- [x] Re-validation required — promoted models in `ensemble_config.json` (especially MU, ~100% trade rate) need re-gating once realistic impact costs are reflected in leaderboard metrics

**Not proceeding with implementation** per the skill — let me know if this map looks right or if you want scope adjusted (e.g., start with just the cost formula in `PositionManager` and defer the `RawVolume`/ADV plumbing).
