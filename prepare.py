"""
autoresearch-trading: prepare.py
DO NOT MODIFY — this is the fixed data prep + evaluation harness.

Fetches historical 5-min bars from IBKR TWS, caches locally,
and provides the evaluation function for backtests.
"""

import os
import sys
import json
import time
import pickle
import hashlib
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import numpy as np

# ── Constants ────────────────────────────────────────────────────────────
CACHE_DIR = Path(__file__).parent / "data"
SYMBOLS = ["SPY", "QQQ", "TSLA", "NVDA", "COIN", "AAPL", "AMZN", "META", "MSFT", "AMD"]
BAR_SIZE = "5 mins"
DURATION = "30 D"  # 30 days of history
EVAL_DAYS = 10     # Last 10 days for out-of-sample eval
TRAIN_DAYS = 20    # First 20 days for in-sample optimization

# Realistic trading costs
SLIPPAGE_BPS = 5       # 0.05% slippage per side
COMMISSION_PER_SHARE = 0.005  # IBKR tiered pricing


# ── Data Fetching ────────────────────────────────────────────────────────

def fetch_ibkr_data(symbols: list[str] = None, force_refresh: bool = False) -> dict[str, pd.DataFrame]:
    """Fetch historical 5-min bars from IBKR TWS.

    Returns dict of {symbol: DataFrame} with columns:
    date, open, high, low, close, volume
    """
    symbols = symbols or SYMBOLS
    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / "bars_cache.pkl"

    # Use cache if fresh (< 4 hours old)
    if not force_refresh and cache_file.exists():
        age_hours = (time.time() - cache_file.stat().st_mtime) / 3600
        if age_hours < 4:
            with open(cache_file, "rb") as f:
                data = pickle.load(f)
            # Check if all symbols are cached
            if all(s in data for s in symbols):
                print(f"Using cached data ({age_hours:.1f}h old, {len(data)} symbols)")
                return data

    print("Fetching fresh data from IBKR TWS...")

    try:
        from ib_insync import IB, Stock
        ib = IB()
        ib.connect("127.0.0.1", 7496, clientId=99, readonly=True, timeout=15)
        print(f"Connected to IBKR TWS")
    except Exception as e:
        print(f"IBKR connection failed: {e}")
        print("Falling back to yfinance...")
        return _fetch_yfinance(symbols)

    data = {}
    for symbol in symbols:
        try:
            contract = Stock(symbol, "SMART", "USD")
            ib.qualifyContracts(contract)
            bars = ib.reqHistoricalData(
                contract,
                endDateTime="",
                durationStr=DURATION,
                barSizeSetting=BAR_SIZE,
                whatToShow="TRADES",
                useRTH=True,  # Regular trading hours only
                formatDate=1,
                timeout=30,
            )
            if bars:
                df = pd.DataFrame([{
                    "date": b.date,
                    "open": b.open,
                    "high": b.high,
                    "low": b.low,
                    "close": b.close,
                    "volume": b.volume,
                } for b in bars])
                df["date"] = pd.to_datetime(df["date"])
                df = df.set_index("date").sort_index()
                data[symbol] = df
                print(f"  {symbol}: {len(df)} bars")
            ib.sleep(1)  # Rate limiting
        except Exception as e:
            print(f"  {symbol}: FAILED ({e})")

    ib.disconnect()

    # Cache the data
    with open(cache_file, "wb") as f:
        pickle.dump(data, f)
    print(f"Cached {len(data)} symbols to {cache_file}")

    return data


def _fetch_yfinance(symbols: list[str]) -> dict[str, pd.DataFrame]:
    """Fallback: fetch from yfinance if IBKR unavailable."""
    try:
        import yfinance as yf
    except ImportError:
        print("ERROR: Neither IBKR nor yfinance available. Run: pip install yfinance")
        sys.exit(1)

    data = {}
    for symbol in symbols:
        try:
            df = yf.download(symbol, period="30d", interval="5m", progress=False)
            if df is not None and not df.empty:
                # Normalize column names
                if isinstance(df.columns, pd.MultiIndex):
                    df.columns = df.columns.get_level_values(0)
                df.columns = [c.lower() for c in df.columns]
                df = df[["open", "high", "low", "close", "volume"]]
                data[symbol] = df
                print(f"  {symbol}: {len(df)} bars (yfinance)")
        except Exception as e:
            print(f"  {symbol}: FAILED ({e})")

    CACHE_DIR.mkdir(exist_ok=True)
    cache_file = CACHE_DIR / "bars_cache.pkl"
    with open(cache_file, "wb") as f:
        pickle.dump(data, f)

    return data


def split_data(data: dict[str, pd.DataFrame]) -> tuple[dict, dict]:
    """Split data into train (first 20 days) and eval (last 10 days)."""
    train_data = {}
    eval_data = {}

    for symbol, df in data.items():
        dates = df.index.normalize().unique()
        if len(dates) < 5:
            continue

        split_idx = int(len(dates) * (TRAIN_DAYS / (TRAIN_DAYS + EVAL_DAYS)))
        split_date = dates[split_idx]

        train_data[symbol] = df[df.index < split_date].copy()
        eval_data[symbol] = df[df.index >= split_date].copy()

    return train_data, eval_data


# ── Evaluation ───────────────────────────────────────────────────────────

def evaluate(trades: list[dict]) -> dict:
    """Score a list of trades. This is the ground truth metric.

    Each trade dict must have:
        symbol, direction, entry_price, exit_price, quantity,
        entry_time, exit_time

    Returns metrics dict with the key metric: score
    (composite of profit_factor, win_rate, and risk-adjusted return)
    """
    if not trades:
        return {
            "score": 0.0,
            "total_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "sharpe": 0.0,
            "total_pnl": 0.0,
            "avg_pnl": 0.0,
            "max_drawdown_pct": 0.0,
            "avg_hold_minutes": 0.0,
        }

    pnls = []
    for t in trades:
        direction = 1 if t["direction"] == "LONG" else -1
        raw_pnl = direction * (t["exit_price"] - t["entry_price"]) * t["quantity"]

        # Apply realistic costs
        notional = t["entry_price"] * t["quantity"]
        slippage_cost = notional * SLIPPAGE_BPS / 10000 * 2  # Both sides
        commission = t["quantity"] * COMMISSION_PER_SHARE * 2  # Both sides

        net_pnl = raw_pnl - slippage_cost - commission
        pnls.append(net_pnl)

    pnls = np.array(pnls)
    winners = pnls[pnls > 0]
    losers = pnls[pnls <= 0]

    total_trades = len(pnls)
    win_rate = len(winners) / total_trades * 100 if total_trades > 0 else 0
    gross_profit = winners.sum() if len(winners) > 0 else 0
    gross_loss = abs(losers.sum()) if len(losers) > 0 else 0.001
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else 0

    # Sharpe ratio (annualized, assuming ~78 bars per day, 252 trading days)
    if len(pnls) > 1 and pnls.std() > 0:
        sharpe = (pnls.mean() / pnls.std()) * np.sqrt(252)
    else:
        sharpe = 0.0

    # Max drawdown
    cumulative = np.cumsum(pnls)
    peak = np.maximum.accumulate(cumulative)
    drawdowns = (cumulative - peak)
    max_dd = abs(drawdowns.min()) if len(drawdowns) > 0 else 0
    starting_capital = 25000.0
    max_dd_pct = max_dd / starting_capital * 100

    # Hold times
    hold_minutes = []
    for t in trades:
        if "entry_time" in t and "exit_time" in t:
            try:
                e1 = pd.Timestamp(t["entry_time"])
                e2 = pd.Timestamp(t["exit_time"])
                hold_minutes.append((e2 - e1).total_seconds() / 60)
            except:
                pass
    avg_hold = np.mean(hold_minutes) if hold_minutes else 0

    # ── THE SCORE ──
    # Composite metric that rewards high win rate + high profit factor + consistency
    # Win rate is weighted heavily since user wants 80%+
    wr_score = min(win_rate / 100, 1.0)  # 0-1, where 1 = 100% WR
    pf_score = min(profit_factor / 5.0, 1.0)  # 0-1, where 1 = PF of 5+
    sharpe_score = min(max(sharpe, 0) / 3.0, 1.0)  # 0-1, where 1 = Sharpe 3+
    trade_count_score = min(total_trades / 50, 1.0)  # Penalize too few trades

    # Heavily weight win rate (user wants 80%+)
    score = (
        0.40 * wr_score +
        0.25 * pf_score +
        0.20 * sharpe_score +
        0.15 * trade_count_score
    )

    # Bonus for hitting 80%+ win rate
    if win_rate >= 80:
        score *= 1.2

    # Penalty for max drawdown > 5%
    if max_dd_pct > 5:
        score *= 0.8

    return {
        "score": round(score, 6),
        "total_trades": total_trades,
        "win_rate": round(win_rate, 1),
        "profit_factor": round(profit_factor, 2),
        "sharpe": round(sharpe, 2),
        "total_pnl": round(pnls.sum(), 2),
        "avg_pnl": round(pnls.mean(), 2),
        "max_drawdown_pct": round(max_dd_pct, 2),
        "avg_hold_minutes": round(avg_hold, 1),
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
    }


def print_results(metrics: dict, label: str = "Results"):
    """Print metrics in the standard format for grep extraction."""
    print(f"\n--- {label} ---")
    for k, v in metrics.items():
        print(f"{k}: {v}")


# ── Main ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== autoresearch-trading: Data Preparation ===\n")

    data = fetch_ibkr_data()

    if not data:
        print("ERROR: No data fetched. Ensure IBKR TWS is running or install yfinance.")
        sys.exit(1)

    train, eval_ = split_data(data)

    print(f"\nData split:")
    print(f"  Train: {sum(len(df) for df in train.values())} bars across {len(train)} symbols")
    print(f"  Eval:  {sum(len(df) for df in eval_.values())} bars across {len(eval_)} symbols")
    print(f"\nData ready. Run: python strategy.py")
