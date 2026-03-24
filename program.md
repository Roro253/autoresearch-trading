# autoresearch-trading

Autonomous trading strategy research. You are an AI researcher tasked with finding
a trading strategy that achieves **80%+ win rate** with a positive profit factor.

## Setup

To set up a new experiment, work with the user to:

1. **Agree on a run tag**: propose a tag based on today's date (e.g. `mar24`). The branch `autoresearch/<tag>` must not already exist.
2. **Create the branch**: `git checkout -b autoresearch/<tag>` from current main.
3. **Read the in-scope files**: The repo is small. Read these files for full context:
   - `README.md` — repository context.
   - `prepare.py` — fixed constants, data prep, evaluation harness. **Do not modify.**
   - `strategy.py` — the file you modify. Strategy logic, parameters, indicators, signals.
4. **Verify data exists**: Run `python prepare.py` to fetch and cache market data from IBKR TWS (must be running) or yfinance fallback.
5. **Initialize results.tsv**: Create `results.tsv` with just the header row. The baseline will be recorded after the first run.
6. **Confirm and go**: Confirm setup looks good.

Once you get confirmation, kick off the experimentation.

## Experimentation

Each experiment runs a backtest against ~30 days of 5-minute bar data for multiple stocks. You launch it simply as: `python strategy.py`.

**What you CAN do:**
- Modify `strategy.py` — this is the only file you edit. Everything is fair game: strategy logic, indicators, entry/exit rules, filters, position sizing, parameters, symbols, time filters. You can completely rewrite the strategy approach.

**What you CANNOT do:**
- Modify `prepare.py`. It contains the fixed evaluation harness, data fetching, and scoring function.
- Install new packages. You can only use: pandas, numpy, and Python stdlib.
- Modify the evaluation function. The `evaluate()` function in `prepare.py` is the ground truth metric.

**The goal: achieve the highest `score` with `win_rate >= 80%` on the EVAL (out-of-sample) data.**

The scoring function rewards:
- **Win rate** (40% weight) — heavily weighted, target is 80%+
- **Profit factor** (25% weight) — gross profit / gross loss
- **Sharpe ratio** (20% weight) — risk-adjusted return
- **Trade count** (15% weight) — penalizes too few trades (need statistical significance)

A 1.2x bonus is applied if win_rate >= 80%. A 0.8x penalty if max drawdown > 5%.

**Realistic costs are baked in**: 5 bps slippage + $0.005/share commission per side. Your strategy must be profitable AFTER these costs.

**The data split:**
- Train: first ~20 trading days (in-sample — optimize here)
- Eval: last ~10 trading days (out-of-sample — this is what counts)

Overfitting warning: if train score >> eval score, you're overfitting. The eval score is what matters.

## Strategy ideas to explore

Think beyond simple breakout strategies. Here are research directions:

### High win-rate approaches (aim for 80%+):
- **Mean reversion with tight take-profits**: Enter on RSI/Bollinger oversold, exit on small mean reversion. Small wins, very high WR.
- **VWAP reversion**: Price deviates from VWAP → bet on return. Works especially well in range-bound markets.
- **Gap fill strategies**: Stocks that gap up/down at open tend to fill the gap within the first hour. ~70-80% fill rate historically.
- **Narrow range + breakout confirmation**: Wait for very tight ranges (NR4/NR7), enter only after confirmed breakout with volume + close beyond level.
- **Scalping with wide stops, tight targets**: Risk/reward < 1 but win rate > 80%. E.g., target 0.3 ATR, stop 1.5 ATR.
- **Time-of-day patterns**: Certain times (10:00-10:30 AM, 3:00-3:30 PM) have reliable directional tendencies.
- **Momentum exhaustion**: After a strong move (3+ ATR in a direction), fade the move with a tight target.

### Indicator combinations:
- RSI + Bollinger Bands + Volume confirmation
- VWAP + EMA crossover + Time filter
- ADX (trend strength) + RSI (overbought/oversold)
- Keltner Channel squeeze → breakout
- Market internals (if SPY > VWAP, only take longs on other stocks)

### Risk management innovations:
- Trailing stops that tighten over time
- Time-based stops (exit after N bars regardless)
- Scaling in/out (partial position entry/exit)
- Regime-aware position sizing (smaller in choppy markets)

## Output format

The script prints results like this:

```
--- EVAL (out-of-sample) ---
score: 0.423000
total_trades: 47
win_rate: 65.3
profit_factor: 1.85
sharpe: 1.23
total_pnl: 312.45
```

Extract the key metrics: `grep "^score:\|^win_rate:\|^profit_factor:\|^total_trades:" run.log`

## Logging results

When an experiment is done, log it to `results.tsv` (tab-separated).

The TSV has a header row and 7 columns:

```
commit	score	win_rate	profit_factor	total_trades	status	description
```

1. git commit hash (short, 7 chars)
2. eval score (e.g. 0.423000) — use 0.000000 for crashes
3. eval win_rate (e.g. 65.3) — use 0.0 for crashes
4. eval profit_factor (e.g. 1.85) — use 0.00 for crashes
5. eval total_trades (e.g. 47) — use 0 for crashes
6. status: `keep`, `discard`, or `crash`
7. short text description of what this experiment tried

Example:

```
commit	score	win_rate	profit_factor	total_trades	status	description
a1b2c3d	0.350000	42.0	1.06	85	keep	baseline ORB strategy
b2c3d4e	0.520000	72.5	2.10	63	keep	mean reversion RSI<30 w/ tight TP
c3d4e5f	0.610000	81.2	1.45	48	keep	VWAP reversion + volume filter
d4e5f6g	0.000000	0.0	0.00	0	crash	attempted ML features (import error)
```

## The experiment loop

The experiment runs on a dedicated branch (e.g. `autoresearch/mar24`).

LOOP FOREVER:

1. Look at the git state: the current branch/commit we're on, and recent results in results.tsv
2. **Think about what to try**: Look at what worked, what didn't, and reason about WHY. Don't just random-walk through parameters — form hypotheses.
3. Modify `strategy.py` with your experimental idea
4. git commit
5. Run the experiment: `python strategy.py > run.log 2>&1`
6. Read out the results: `grep "^score:\|^win_rate:\|^profit_factor:\|^total_trades:\|^total_pnl:" run.log`
7. If the grep output is empty, the run crashed. Run `tail -n 50 run.log` to debug.
8. Record the results in results.tsv (do NOT commit results.tsv)
9. If score improved AND win_rate is acceptable, keep the commit
10. If score is equal or worse, `git reset --hard HEAD~1` to discard

**Key rule**: The eval (out-of-sample) score is what matters. If train is great but eval is worse, that's overfitting — discard.

**The 80% target**: You are specifically trying to find a strategy with 80%+ win rate on out-of-sample data. This likely means moving AWAY from breakout strategies (which have ~40-50% WR) and toward mean-reversion or tight-target approaches.

**Research strategy**: Don't just tweak parameters. Try fundamentally different approaches:
- Experiment 1-5: Establish baselines with different strategy types
- Experiment 6-15: Deep-dive the most promising type
- Experiment 16+: Refine the best approach, tune parameters, add filters

**NEVER STOP**: Once the experiment loop has begun, do NOT pause to ask the human. The human might be asleep. You are autonomous. If you run out of ideas, think harder — try combining approaches, try new indicators, try different time windows. The loop runs until the human interrupts you.

**Timeout**: Each backtest should complete in under 30 seconds. If it takes longer, something is wrong — simplify.

**Crashes**: If a run crashes, fix and re-run if it's a simple bug. If the approach is fundamentally broken, discard and try something else.

## What makes a great experiment

1. **Has a clear hypothesis**: "I think mean reversion with RSI < 25 will have higher WR because extreme oversold conditions revert more reliably"
2. **Changes one thing at a time**: Don't change 5 parameters at once. Isolate variables.
3. **Considers overfitting**: If it works amazing on train but poorly on eval, it's overfit.
4. **Thinks about market microstructure**: Why would this edge exist? Who is on the other side?
5. **Is realistic**: Accounts for slippage, commissions, and liquidity.
