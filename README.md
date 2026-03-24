# autoresearch-trading

Autonomous AI-driven trading strategy research, inspired by [Karpathy's autoresearch](https://github.com/karpathy/autoresearch).

An AI agent autonomously experiments with trading strategies overnight, keeping what works and discarding what doesn't. The goal: find a strategy with **80%+ win rate** on out-of-sample data.

## How it works

```
┌─────────────────────────────────────────────────┐
│                 EXPERIMENT LOOP                   │
│                                                   │
│  1. AI reads results.tsv (what worked/didn't)    │
│  2. Forms a hypothesis                            │
│  3. Modifies strategy.py                          │
│  4. Runs backtest (python strategy.py) ~10 sec    │
│  5. Evaluates: score, win_rate, profit_factor     │
│  6. Keep if improved, discard if worse             │
│  7. GOTO 1                                        │
│                                                   │
│  ~360 experiments/hour × 8 hours = ~2,880 runs   │
└─────────────────────────────────────────────────┘
```

Three files:
- **`prepare.py`** — Data fetching (IBKR/yfinance), evaluation harness. **Do not modify.**
- **`strategy.py`** — Strategy logic. **The AI modifies this.** Entry/exit rules, indicators, parameters.
- **`program.md`** — Instructions for the AI agent. **The human modifies this.**

## Quick start

```bash
# 1. Fetch market data (IBKR TWS must be running, or falls back to yfinance)
python prepare.py

# 2. Run baseline backtest
python strategy.py

# 3. Start autonomous research
# Open Claude Code in this repo and prompt:
#   "Read program.md and let's kick off a new experiment!"
```

## Requirements

- Python 3.10+
- pandas, numpy
- IBKR TWS running (for best data) or yfinance as fallback
- ib_insync (`pip install ib_insync`)

## Design

- **Fixed evaluation**: `prepare.py` scores strategies with realistic costs (5 bps slippage + commissions)
- **Train/eval split**: First 20 days for optimization, last 10 days for out-of-sample validation
- **Composite score**: 40% win rate + 25% profit factor + 20% Sharpe + 15% trade count
- **80% WR bonus**: Strategies hitting 80%+ win rate get a 1.2x score multiplier
