import warnings

import gymnasium as gym
from gymnasium import spaces
import numpy as np
from collections import deque

from src.market_impact import almgren_chriss_cost, halflife_to_decay_rate, PermanentImpactTracker


LEADERBOARD_VERSION = 2

class PositionManager:
    """Handles portfolio math, fractional/integer scaling, and transaction costs.

    impact_alpha/impact_beta default to 0.0, which keeps every code path below
    byte-identical to the pre-AC flat-fee behavior (see test_position_manager_cost.py
    for the standalone cost-model tests, and test_ac_impact_wiring.py for the
    zero-vs-nonzero regression check on this class).
    """
    def __init__(self, initial_balance, transaction_cost_rate, trade_penalty, spread_bps=0.0, slippage_bps=0.0,
                 impact_alpha=0.0, impact_beta=0.0, impact_decay_halflife=5.0,
                 realistic_execution=False, rebalance_band=0.05):
        self.initial_balance = float(initial_balance)
        self.transaction_cost_rate = float(transaction_cost_rate)
        self.trade_penalty = float(trade_penalty)
        self.spread_bps = max(float(spread_bps), 0.0)
        self.slippage_bps = max(float(slippage_bps), 0.0)
        self.realistic_execution = bool(realistic_execution)
        self.rebalance_band = max(float(rebalance_band), 0.0)
        self.impact_alpha = max(float(impact_alpha), 0.0)
        self.impact_beta = max(float(impact_beta), 0.0)
        self.impact_enabled = self.impact_alpha > 0.0 or self.impact_beta > 0.0
        self._impact_tracker = (
            PermanentImpactTracker(decay_rate=halflife_to_decay_rate(impact_decay_halflife))
            if self.impact_enabled else None
        )
        self.reset()

    def reset(self):
        self.balance = self.initial_balance
        self.shares_held = 0
        self.net_worth = self.initial_balance
        self.peak_net_worth = self.initial_balance
        self.current_weight = 0.0
        self.time_in_position = 0
        self.entry_price = 0.0
        # Weight we last actually traded to; realistic_execution re-solves the share count
        # only when the requested weight departs from this by at least rebalance_band.
        self._last_target_weight = 0.0
        if self._impact_tracker is not None:
            self._impact_tracker.reset()

    def step(self, target_weight, current_price, adv=None, sigma=None):
        target_weight = float(np.clip(target_weight, -1.0, 1.0))

        # Debounce: Do not incur fees for micro-adjustments smaller than 5% portfolio shift
        if abs(target_weight - self.current_weight) < 0.05:
            target_weight = self.current_weight

        # Permanent impact from prior trades persists and decays each bar, shifting the
        # reference price used for this bar's sizing/valuation/execution regardless of
        # whether a trade happens now.
        if self.impact_enabled:
            self._impact_tracker.decay()
            effective_price = current_price * (1.0 + self._impact_tracker.offset)
        else:
            effective_price = current_price

        target_value = target_weight * self.net_worth

        if self.realistic_execution:
            # Trade on a change of INTENT, not on price drift.
            #
            # The legacy path re-solves floor(net_worth / price) every bar. Because
            # target_value is marked at the PREVIOUS bar's net_worth while effective_price is
            # the CURRENT bar's, any price move that crosses an integer share boundary yields
            # delta_shares != 0 -- a real, costed trade from an agent whose action never
            # changed. Measured on AMD's test split with the action pinned to long:
            # 115/439 bars at $1k, 377/439 at $10k, costing ~3.3-3.6% of capital to stand still.
            #
            # For a single asset, holding shares constant already maintains the position;
            # re-solving merely chases residual cash. So re-solve only when the requested
            # weight moves at least rebalance_band from the weight we last actually traded to.
            if abs(target_weight - self._last_target_weight) < self.rebalance_band:
                target_shares = self.shares_held
            else:
                target_shares = int(target_value // effective_price)
                # Advance the anchor only when the re-solve actually moves shares. If the
                # request floors to the current share count (e.g. a capped step worth less
                # than one share), recording it anyway would park the agent inside the
                # band at that request forever and it would never enter once affordable.
                if target_shares != self.shares_held:
                    self._last_target_weight = target_weight
        else:
            target_shares = int(target_value // effective_price)

        delta_shares = target_shares - self.shares_held

        trade_executed = delta_shares != 0
        # Distinguishes a policy-driven position change from a same-side drift rebalance.
        # The cooldown counter keys off this, not off trade_executed -- otherwise forced
        # rebalances re-arm min_hold_bars faster than it can expire and livelock the agent.
        position_changed = trade_executed and (
            self.shares_held == 0 or target_shares == 0 or (self.shares_held > 0) != (target_shares > 0)
        )
        fee = 0.0
        execution_price = effective_price
        gross_value = 0.0

        trade_penalty_paid = 0.0
        permanent_impact_cost = 0.0
        temporary_impact_cost = 0.0
        price_impact_cost = 0.0

        if trade_executed:
            side = 1.0 if delta_shares > 0 else -1.0
            spread_component = (self.spread_bps * 1e-4) * 0.5
            slippage_component = self.slippage_bps * 1e-4
            impact = spread_component + slippage_component

            if self.impact_enabled and adv is not None and adv > 0:
                ac_cost = almgren_chriss_cost(
                    trade_shares=delta_shares, price=effective_price, adv=adv, sigma=(sigma or 0.0),
                    alpha=self.impact_alpha, beta=self.impact_beta, epsilon=0.0,
                )
                notional_est = abs(delta_shares) * effective_price
                if notional_est > 0:
                    impact += (ac_cost.permanent_impact + ac_cost.temporary_impact) / notional_est
                    self._impact_tracker.apply(side * (ac_cost.permanent_impact / notional_est))
                permanent_impact_cost = ac_cost.permanent_impact
                temporary_impact_cost = ac_cost.temporary_impact

            execution_price = max(effective_price * (1.0 + (side * impact)), 1e-8)

            gross_value = abs(delta_shares) * execution_price
            fee = gross_value * self.transaction_cost_rate
            price_impact_cost = abs(gross_value - abs(delta_shares) * effective_price)

            self.balance -= (delta_shares * execution_price) + fee
            self.shares_held = target_shares

            if self.trade_penalty > 0:
                trade_penalty_paid = float(self.trade_penalty)
                self.balance -= trade_penalty_paid

            if target_weight != 0 and self.current_weight == 0:
                self.entry_price = effective_price
                self.time_in_position = 0

        prev_net_worth = self.net_worth
        # Net worth is cash balance + market value of shares
        self.net_worth = self.balance + (self.shares_held * effective_price)
        self.peak_net_worth = max(self.peak_net_worth, self.net_worth)

        if self.shares_held == 0:
            self.current_weight = 0.0
            self.entry_price = 0.0
            self.time_in_position = 0
        else:
            if self.realistic_execution:
                # Realized exposure, not requested intent. Integer-share truncation means the
                # two diverge (measured mean -0.069, max 0.097 at $1k), and current_weight
                # feeds reward attribution, the turnover penalty, action masking, the delta
                # cap, and the observation -- so intent-as-state propagates that error everywhere.
                self.current_weight = (self.shares_held * effective_price) / max(self.net_worth, 1e-8)
            else:
                # Legacy: record the requested target weight.
                self.current_weight = target_weight
            self.time_in_position += 1

        portfolio_return = (self.net_worth / max(prev_net_worth, 1e-8)) - 1.0
        drawdown = (self.peak_net_worth - self.net_worth) / max(self.peak_net_worth, 1e-8)

        # unrealized_pnl_pct for the observation state
        unrealized_pnl_pct = 0.0
        if self.entry_price > 0:
            ratio = effective_price / self.entry_price
            unrealized_pnl_pct = ratio - 1.0 if self.shares_held > 0 else 1.0 - ratio

        return (
            trade_executed, portfolio_return, drawdown, unrealized_pnl_pct, execution_price, fee,
            trade_penalty_paid, gross_value, permanent_impact_cost, temporary_impact_cost, price_impact_cost,
            position_changed,
        )


class RewardEvaluator:
    """Strategy pattern for varying reward schemas (Legacy, Sharpe, Sortino, Hybrid)."""
    def __init__(
        self,
        mode,
        rolling_window,
        epsilon,
        return_scale,
        pnl_scale,
        dir_scale,
        hold_scale,
        dd_scale,
        action_scale,
        turnover_scale,
        clip,
        sharpe_scale=0.0,
    ):
        self.mode = mode.lower()
        self.epsilon = epsilon
        self.return_scale = return_scale
        self.pnl_scale = pnl_scale
        self.dir_scale = dir_scale
        self.hold_scale = hold_scale
        self.dd_scale = dd_scale
        self.action_scale = action_scale
        self.turnover_scale = turnover_scale
        self.clip = clip
        self.sharpe_scale = sharpe_scale  # NEW: Sharpe as secondary regularizer (Variant B)
        self.returns_buffer = deque(maxlen=rolling_window)

    def calculate(self, portfolio_return, realized_return, exposure_weight, weight_change, trade_executed, drawdown):
        strategy_realized_return = exposure_weight * realized_return
        self.returns_buffer.append(strategy_realized_return)

        pnl_reward = self._pnl_reward(portfolio_return)
        hold_penalty = -self.hold_scale * abs(realized_return) if abs(exposure_weight) < 0.1 else 0.0
        action_bonus = self.action_scale if trade_executed else 0.0
        turnover_penalty = -self.turnover_scale * abs(weight_change)
        dd_penalty = -self.dd_scale * drawdown
        
        directional_reward = strategy_realized_return

        base_reward = 0.0
        risk_metric = 0.0

        if self.mode == "sharpe":
            risk_metric = self._sharpe()
            base_reward = self.return_scale * risk_metric
        elif self.mode == "sortino":
            risk_metric = self._sortino()
            base_reward = self.return_scale * risk_metric
        else:  # legacy
            base_reward = self.return_scale * portfolio_return

        # Directional shaping and penalties apply across all reward modes
        # so hyperparameters behave consistently in legacy/sharpe/sortino experiments.
        total = base_reward + pnl_reward + (self.dir_scale * directional_reward) + hold_penalty + action_bonus + turnover_penalty + dd_penalty
        return (
            float(np.clip(total, -self.clip, self.clip)),
            risk_metric,
            strategy_realized_return,
            directional_reward,
            pnl_reward,
            hold_penalty,
            action_bonus,
            turnover_penalty,
            dd_penalty,
        )

    def _pnl_reward(self, portfolio_return):
        return self.pnl_scale * float(portfolio_return)

    def _sharpe(self):
        if len(self.returns_buffer) < 2: return 0.0
        rets = np.array(self.returns_buffer)
        std = np.std(rets)
        return np.mean(rets) / std if std > self.epsilon else 0.0

    def _sortino(self):
        if len(self.returns_buffer) < 2: return 0.0
        rets = np.array(self.returns_buffer)
        downside = rets[rets < 0]
        mean = np.mean(rets)
        if len(downside) < 1: return mean / self.epsilon if mean > 0 else 0.0
        d_std = np.std(downside)
        return mean / d_std if d_std > self.epsilon else (mean / self.epsilon if mean > 0 else 0.0)
    
    def reset(self):
        self.returns_buffer.clear()


class TradingEnv(gym.Env):
    """
    OOP Refactored Continuous Trading Environment.
    Supports fractional sizing (-1.0 to 1.0) and maintains independent state tracking.

    min_hold_bars: When > 0, enforces a minimum holding period between position flips.
    After any executed trade, further execution is blocked for min_hold_bars steps.
    The agent's desired action continues to be recorded normally; only execution is
    deferred. Default=0 disables the constraint (full backward compatibility).
    """
    def __init__(
        self,
        df,
        initial_balance=1000,
        include_position_in_observation=True,
        transaction_cost_rate=0.0,
        trade_penalty=0.0,
        reward_return_scale=1.0,
        reward_pnl_scale=0.0,
        reward_direction_scale=0.40,
        reward_hold_penalty_scale=0.10,
        reward_drawdown_penalty_scale=0.10,
        reward_action_bonus_scale=0.02,
        reward_turnover_penalty_scale=0.05,
        reward_clip=1.0,
        reward_ignore_transaction_cost=False,
        execution_mode="next_bar",
        spread_bps=0.0,
        slippage_bps=0.0,
        max_weight_delta_per_step=0.0,
        market_feature_columns=None,
        reward_mode="legacy",
        rolling_reward_window=100,
        reward_epsilon=1e-6,
        reward_sharpe_scale=0.0,
        long_only=False,
        binary_actions=False,
        max_episode_steps=0,
        random_start=False,
        min_hold_bars=0,
        use_cooldown_obs=False,
        impact_alpha=0.0,
        impact_beta=0.0,
        adv_window=20,
        impact_decay_halflife=5.0,
        realistic_execution=False,
        rebalance_band=0.05,
    ):
        super(TradingEnv, self).__init__()
        self.df = df
        self.include_position = bool(include_position_in_observation)
        self.current_step = 0
        self.start_step = 0
        self.max_episode_steps = int(max_episode_steps)
        self.random_start = bool(random_start)
        self.buy_hold_shares = 0.0
        self.price_column = 'RawClose' if 'RawClose' in self.df.columns else 'Close'
        self.execution_mode = str(execution_mode).lower()
        self.long_only = bool(long_only)
        self.binary_actions = bool(binary_actions)
        self.reward_ignore_transaction_cost = bool(reward_ignore_transaction_cost)
        self.max_weight_delta_per_step = float(max_weight_delta_per_step)
        self.min_hold_bars = int(min_hold_bars)
        self.use_cooldown_obs = bool(use_cooldown_obs)
        self.realistic_execution = bool(realistic_execution)
        if self.max_weight_delta_per_step < 0.0:
            raise ValueError("max_weight_delta_per_step must be >= 0.0")
        if self.max_weight_delta_per_step > 2.0:
            raise ValueError("max_weight_delta_per_step must be <= 2.0")
        # Deadlock guard: the 5% weight debounce in PositionManager.step erases any capped
        # request within 0.05 of current_weight, so a cap in (0, 0.05) silently trains a
        # permanently-flat agent rather than a slower one.
        if 0.0 < self.max_weight_delta_per_step < 0.05:
            raise ValueError(
                f"max_weight_delta_per_step={self.max_weight_delta_per_step} is in the dead zone (0, 0.05): "
                "the 5% debounce erases every capped request, producing an agent that can never open a "
                "position. Use 0.0 to disable the cap, or a value >= 0.05."
            )
        if self.min_hold_bars < 0:
            raise ValueError("min_hold_bars must be >= 0")
        if self.execution_mode not in {"same_bar", "next_bar"}:
            raise ValueError("execution_mode must be one of: same_bar, next_bar")
        self.pending_target_weight = 0.0
        # Cooldown counter: tracks bars elapsed since the last executed trade.
        # Initialized to min_hold_bars so bar 0 is freely tradeable.
        self.bars_since_last_trade = self.min_hold_bars

        # AC market-impact cost model: opt-in via impact_alpha/impact_beta (default 0.0,
        # fully backward compatible). When enabled, both RawVolume (for the ADV
        # participation-rate denominator) and RelATR (for sigma) must be present in df --
        # fail loudly here rather than silently feeding NaN/zero impact downstream.
        self._impact_enabled = float(impact_alpha) > 0.0 or float(impact_beta) > 0.0
        if self._impact_enabled:
            if "RawVolume" not in self.df.columns:
                raise ValueError(
                    "impact_alpha/impact_beta > 0 requires a 'RawVolume' column in df "
                    "(participation-rate denominator) -- rebuild the cache via refresh_ticker_caches.py"
                )
            if "RelATR" not in self.df.columns:
                raise ValueError(
                    "impact_alpha/impact_beta > 0 requires a 'RelATR' column in df (sigma source)"
                )
            # Trailing ADV ending at T-1: bar T's own volume isn't known at execution time
            # under next_bar execution, so using it would reintroduce look-ahead.
            self._adv_series = self.df["RawVolume"].rolling(int(adv_window), min_periods=1).mean().shift(1)
        else:
            self._adv_series = None

        # Affordability guard: a cap smaller than one share's weight can never buy anything,
        # so current_weight snaps back to 0 each bar and the agent is permanently flat.
        # Warn rather than raise -- price varies across the episode, so this is a heuristic
        # on the opening bar, not a hard invariant.
        if self.max_weight_delta_per_step > 0.0 and len(self.df) > 0:
            _first_price = float(self.df.loc[0, self.price_column])
            _one_share_w = _first_price / max(float(initial_balance), 1e-8)
            if self.max_weight_delta_per_step < _one_share_w:
                warnings.warn(
                    f"max_weight_delta_per_step={self.max_weight_delta_per_step} is below the weight of a "
                    f"single share ({_one_share_w:.3f} at price {_first_price:.2f} / balance {initial_balance}). "
                    "The agent cannot afford one share per step and will likely stay flat for the whole episode. "
                    f"Use a cap >= {_one_share_w:.3f} or raise initial_balance.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # OOP Subsystems
        self.pm = PositionManager(
            initial_balance,
            transaction_cost_rate,
            trade_penalty,
            spread_bps=spread_bps,
            slippage_bps=slippage_bps,
            impact_alpha=impact_alpha,
            impact_beta=impact_beta,
            impact_decay_halflife=impact_decay_halflife,
            realistic_execution=realistic_execution,
            rebalance_band=rebalance_band,
        )
        self.re = RewardEvaluator(
            reward_mode, rolling_reward_window, reward_epsilon,
            reward_return_scale, reward_pnl_scale, reward_direction_scale, reward_hold_penalty_scale,
            reward_drawdown_penalty_scale, reward_action_bonus_scale, reward_turnover_penalty_scale, reward_clip,
            sharpe_scale=reward_sharpe_scale
        )

        # Action Space: Discrete(2) for binary_actions mode, else continuous Box
        # binary_actions=True → Discrete(2): 0=flat/cash, 1=full long
        # binary_actions=False → Box(-1, 1): continuous fractional sizing
        if self.binary_actions:
            self.action_space = spaces.Discrete(2)
        else:
            self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)

        # Observation Space Configuration
        if market_feature_columns is None:
            if all(col in self.df.columns for col in ["Open", "High", "Low", "Close", "Volume"]):
                self.market_feature_columns = ["Open", "High", "Low", "Close", "Volume"]
            else:
                potential_cols = [
                    "LogReturn", "VolLogDiff", "RelRange", "RelOpen", "RelMACD", "RSI_Centered",
                    "RelATR", "BB_Width", "BB_Upper_Dist", "BB_Lower_Dist", "SMA_Trend",
                    "RelVWAP", "MACD_Signal_Rel", "MACD_Hist_Rel"
                ]
                self.market_feature_columns = [col for col in potential_cols if col in self.df.columns]
        else:
            self.market_feature_columns = market_feature_columns

        self.news_feature_columns = [
            "NewsCount", "SentimentMean", "SentimentStd", "SentimentMin", "SentimentMax",
            "SentimentConfidenceMean", "SentimentGeminiShare", "SentimentOllamaShare"
        ]
        self.active_news_columns = [col for col in self.news_feature_columns if col in self.df.columns]

        # Base market + news + [balance, shares_held]
        state_count = 2

        # + [current_weight, unrealized_pnl, time_in_position]
        if self.include_position:
            state_count += 3

        if self.use_cooldown_obs:
            state_count += 1

        observation_size = len(self.market_feature_columns) + len(self.active_news_columns) + state_count
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(observation_size,), dtype=np.float32)

    def _apply_max_weight_delta(self, current_weight, desired_weight):
        """Cap exposure changes per step when realism gating is enabled."""
        desired_weight = float(np.clip(desired_weight, -1.0, 1.0))
        if self.max_weight_delta_per_step <= 0.0:
            return desired_weight, False

        lower = max(-1.0, float(current_weight) - self.max_weight_delta_per_step)
        upper = min(1.0, float(current_weight) + self.max_weight_delta_per_step)
        capped_weight = float(np.clip(desired_weight, lower, upper))
        was_limited = abs(capped_weight - desired_weight) > 1e-12
        return capped_weight, was_limited

    def _get_obs(self, unrealized_pnl=0.0):
        row = self.df.loc[self.current_step]
        market_values = [float(row[col]) for col in self.market_feature_columns]
        news_values = [float(row[col]) for col in self.active_news_columns]
        
        if self.use_cooldown_obs:
            current_price = max(float(row[self.price_column]), 1e-8)
            norm_balance = self.pm.balance / self.pm.initial_balance
            norm_shares = (self.pm.shares_held * current_price) / self.pm.initial_balance
            account_state = [norm_balance, norm_shares]
        else:
            account_state = [self.pm.balance, self.pm.shares_held]
            
        if self.include_position:
            account_state.extend([self.pm.current_weight, unrealized_pnl, self.pm.time_in_position])
            
        if self.use_cooldown_obs:
            cooldown_active = self.min_hold_bars > 0 and self.bars_since_last_trade < self.min_hold_bars
            account_state.append(1.0 if cooldown_active else 0.0)
            
        return np.array(market_values + news_values + account_state, dtype=np.float32)

    def action_masks(self) -> np.ndarray:
        """
        Returns a boolean array indicating which actions are valid.
        Used by sb3_contrib.MaskablePPO for discrete action spaces.
        """
        if not self.binary_actions:
            return np.array([True, True])
            
        cooldown_active = self.min_hold_bars > 0 and self.bars_since_last_trade < self.min_hold_bars
        if cooldown_active:
            # If cooldown is active, the agent cannot trade and must stick to the current position.
            # Map pm.current_weight to action indices (0: flat/cash, 1: long).
            current_is_long = self.pm.current_weight > 0.5
            if current_is_long:
                return np.array([False, True])  # Only Action 1 is valid
            else:
                return np.array([True, False])  # Only Action 0 is valid
        else:
            return np.array([True, True])  # Both actions are valid

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if self.random_start and self.max_episode_steps > 0 and len(self.df) > self.max_episode_steps:
            self.start_step = np.random.randint(0, len(self.df) - self.max_episode_steps)
        else:
            self.start_step = 0
            
        self.current_step = self.start_step
        self.pending_target_weight = 0.0
        self.pm.reset()
        self.re.reset()
        # Reset cooldown: start ready-to-trade (counter at min_hold_bars means no cooldown active)
        self.bars_since_last_trade = self.min_hold_bars
        
        current_price = max(float(self.df.loc[self.current_step, self.price_column]), 1e-8)
        self.buy_hold_shares = self.pm.initial_balance / current_price
        
        return self._get_obs(), {}
    
    @property
    def net_worth(self):
        # Expose net_worth for backwards compatibility scripts reading the env
        return self.pm.net_worth

    @property
    def position(self):
        # Translate continuous to discrete notation for backwards compatibility with downstream analytics
        if self.pm.current_weight > 0.1: return 1
        if self.pm.current_weight < -0.1: return 2
        return 0

    def step(self, action):
        # Accept scalar, 0-d ndarray, or 1-d action arrays from different callers/SB3 wrappers.
        action_array = np.asarray(action)
        if action_array.ndim == 0:
            raw_action = action_array.item()
        else:
            raw_action = action_array.reshape(-1)[0]

        if self.binary_actions:
            # Discrete(2) space: 0=flat/cash, 1=full long.
            # Integer actions are passed directly; float values from evaluation
            # rollouts are rounded to the nearest integer.
            discrete_action = int(round(float(raw_action)))
            discrete_action = max(0, min(1, discrete_action))
            desired_target_weight = 1.0 if discrete_action == 1 else 0.0
        elif isinstance(raw_action, (int, np.integer)) and raw_action in (0, 1, 2):
            # Backward-compat for legacy PPO discrete policies:
            # 0=Hold, 1=Buy(Long), 2=Sell(Short) -> map into continuous target weights.
            desired_target_weight = {0: 0.0, 1: 1.0, 2: -1.0}[int(raw_action)]
        else:
            desired_target_weight = float(raw_action)
            if self.long_only:
                desired_target_weight = max(0.0, desired_target_weight)

        if self.execution_mode == "next_bar":
            execution_target_weight = self.pending_target_weight
            self.pending_target_weight = desired_target_weight
        else:
            execution_target_weight = desired_target_weight

        execution_target_weight_pre_cap = float(execution_target_weight)
            
        current_price = max(float(self.df.loc[self.current_step, self.price_column]), 1e-8)
        pre_trade_weight = float(self.pm.current_weight)
        execution_target_weight, weight_delta_limited = self._apply_max_weight_delta(
            pre_trade_weight,
            execution_target_weight,
        )

        # Minimum hold period: if cooldown is active, lock execution to the current position.
        # The agent's desired action (pending buffer) is unaffected — it continues to accumulate.
        # When cooldown expires, the next step executes the most recently desired weight.
        cooldown_active = self.min_hold_bars > 0 and self.bars_since_last_trade < self.min_hold_bars
        if cooldown_active:
            execution_target_weight = pre_trade_weight

        prev_net_worth = float(self.pm.net_worth)
        
        prev_step = max(0, self.current_step - 1)
        prev_price = max(float(self.df.loc[prev_step, self.price_column]), 1e-8)
        realized_return = (current_price / prev_price) - 1.0 if self.current_step > 0 else 0.0
        
        # Execute trade via Position Manager
        adv = None
        sigma = None
        if self._impact_enabled:
            adv_val = self._adv_series.iloc[self.current_step]
            adv = 0.0 if np.isnan(adv_val) else float(adv_val)
            sigma_val = self.df.loc[self.current_step, "RelATR"]
            sigma = 0.0 if np.isnan(sigma_val) else float(sigma_val)

        (
            trade_executed, portfolio_return, drawdown, unrealized_pnl, execution_price, execution_fee,
            trade_penalty_paid, execution_notional, execution_permanent_impact, execution_temporary_impact,
            execution_price_impact_cost, position_changed,
        ) = self.pm.step(
            execution_target_weight,
            current_price,
            adv=adv,
            sigma=sigma,
        )

        # Update cooldown counter: reset on a position change, increment otherwise.
        # Under realistic_execution the counter keys off position_changed rather than
        # trade_executed: same-side drift rebalances would otherwise re-arm min_hold_bars
        # faster than it expires, livelocking the policy (measured at $10k/min_hold_bars=5,
        # the agent never exited across 249 bars while 161 forced trades still executed).
        _trade_marker = position_changed if self.realistic_execution else trade_executed
        if _trade_marker:
            self.bars_since_last_trade = 0
        else:
            self.bars_since_last_trade = min(self.bars_since_last_trade + 1, self.min_hold_bars)

        # Reward attribution uses prior exposure for this bar's realized return.
        # This avoids crediting a newly opened position for a return that occurred before the trade.
        exposure_weight = pre_trade_weight
        weight_change = float(self.pm.current_weight - pre_trade_weight)

        if self.reward_ignore_transaction_cost:
            # Neutralizes ALL cost reflected in this bar's return: explicit fee/penalty plus
            # any price-embedded cost (spread, slippage, and -- when enabled -- AC permanent/
            # temporary impact). Fixed alongside the AC wiring: previously only fee+penalty
            # were added back, so a nonzero spread_bps/slippage_bps already went un-neutralized
            # by this flag; that gap would otherwise have widened silently under AC.
            ignored_cost = float(execution_fee + trade_penalty_paid + execution_price_impact_cost)
            cost_ratio = ignored_cost / max(prev_net_worth, 1e-8)
            reward_portfolio_return = float(portfolio_return + cost_ratio)
        else:
            reward_portfolio_return = float(portfolio_return)
        
        # Evaluate reward
        reward, risk_metric, strategy_realized_return, dir_rew, pnl_rew, hold_pen, action_bon, turnover_pen, dd_pen = self.re.calculate(
            reward_portfolio_return,
            realized_return,
            exposure_weight,
            weight_change,
            trade_executed,
            drawdown,
        )
        
        self.current_step += 1
        
        episode_ended = False
        if self.max_episode_steps > 0 and (self.current_step - self.start_step) >= self.max_episode_steps:
            episode_ended = True
            
        terminated = episode_ended or self.current_step >= len(self.df) - 1
        truncated = False
        
        if self.re.mode == "sparse":
            if terminated:
                current_price_for_bh = max(float(self.df.loc[min(self.current_step, len(self.df)-1), self.price_column]), 1e-8)
                buy_hold_equity = self.buy_hold_shares * current_price_for_bh
                reward = (self.pm.net_worth / max(buy_hold_equity, 1e-8)) - 1.0
            else:
                reward = 0.0
        
        info = {
            "reward_total": reward,
            "reward_portfolio_return": portfolio_return,
            "reward_direction": dir_rew,
            "reward_pnl": pnl_rew,
            "reward_hold_penalty": hold_pen,
            "reward_action_bonus": action_bon,
            "reward_turnover_penalty": turnover_pen,
            "reward_drawdown_penalty": dd_pen,
            "realized_return": realized_return,
            "reward_drawdown": drawdown,
            "reward_net_worth": self.pm.net_worth,
            "reward_mode": self.re.mode,
            "reward_risk_metric": risk_metric,
            "execution_mode": self.execution_mode,
            "max_weight_delta_per_step": self.max_weight_delta_per_step,
            "min_hold_bars": self.min_hold_bars,
            "cooldown_active": int(cooldown_active),
            "bars_since_last_trade": self.bars_since_last_trade,
            "execution_weight_delta_limited": int(weight_delta_limited),
            "execution_target_weight": execution_target_weight,
            "execution_target_weight_pre_cap": execution_target_weight_pre_cap,
            "desired_target_weight": desired_target_weight,
            "execution_price": execution_price,
            "execution_fee": execution_fee,
            "execution_trade_penalty": trade_penalty_paid,
            "execution_notional": execution_notional,
            "execution_permanent_impact": execution_permanent_impact,
            "execution_temporary_impact": execution_temporary_impact,
            "execution_price_impact_cost": execution_price_impact_cost,
            "execution_position_changed": int(position_changed),
        }

        return self._get_obs(unrealized_pnl), reward, terminated, truncated, info
