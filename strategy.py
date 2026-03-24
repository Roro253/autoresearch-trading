"""
autoresearch-trading: strategy.py
THIS IS THE FILE THE AI AGENT MODIFIES.

Contains the trading strategy logic that gets backtested.
The agent experiments with different approaches, parameters, and logic
to find strategies with 80%+ win rate.

Usage: python strategy.py
"""

import sys
import numpy as np
import pandas as pd
from prepare import fetch_ibkr_data, split_data, evaluate, print_results

# ══════════════════════════════════════════════════════════════════════════
# STRATEGY CONFIGURATION — the agent tunes these
# ══════════════════════════════════════════════════════════════════════════

CONFIG = {
    # Which symbols to trade
    "symbols": ["SPY", "QQQ", "TSLA", "NVDA", "COIN"],

    # Opening Range Breakout parameters
    "opening_range_minutes": 30,    # First N minutes define the range
    "breakout_buffer_pct": 0.0015,  # Price must push through by this %
    "volume_threshold": 1.5,        # Volume must be N x 20-bar avg

    # Risk management
    "stop_loss_atr_mult": 1.5,      # Stop loss = N x ATR
    "take_profit_atr_mult": 2.0,    # Take profit = N x ATR
    "atr_period": 14,               # ATR lookback

    # Position sizing
    "risk_per_trade_pct": 0.02,     # Risk 2% of equity per trade
    "max_positions": 3,             # Max concurrent positions

    # Time filters
    "earliest_entry_bar": 7,        # Don't enter before bar N (after OR forms)
    "latest_entry_bar": 60,         # Don't enter after bar N (~5 hours in)
    "close_eod": True,              # Close all positions end of day

    # Direction filter
    "allow_long": True,
    "allow_short": True,
}


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY LOGIC — the agent can rewrite this entirely
# ══════════════════════════════════════════════════════════════════════════

def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators to the dataframe.

    The agent can add/remove/modify any indicators here.
    """
    df = df.copy()

    # ATR
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift()).abs(),
        (df["low"] - df["close"].shift()).abs(),
    ], axis=1).max(axis=1)
    df["atr"] = tr.rolling(CONFIG["atr_period"]).mean()

    # Volume SMA
    df["vol_sma"] = df["volume"].rolling(20).mean()

    # RSI
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    # VWAP (resets daily)
    df["typical_price"] = (df["high"] + df["low"] + df["close"]) / 3
    # Group by date for daily VWAP
    df["trade_date"] = df.index.date
    df["cum_tp_vol"] = df.groupby("trade_date", group_keys=False).apply(
        lambda g: (g["typical_price"] * g["volume"]).cumsum()
    )
    df["cum_vol"] = df.groupby("trade_date")["volume"].cumsum()
    df["vwap"] = df["cum_tp_vol"] / df["cum_vol"].replace(0, np.nan)

    # EMA 9 and 21
    df["ema9"] = df["close"].ewm(span=9).mean()
    df["ema21"] = df["close"].ewm(span=21).mean()

    return df


def generate_signals(df: pd.DataFrame, symbol: str) -> list[dict]:
    """Generate trade signals for a single symbol on a single day.

    The agent can completely rewrite this function.
    Returns list of signal dicts with: direction, entry_bar_idx, entry_price
    """
    signals = []
    bars_per_day = len(df)
    if bars_per_day < CONFIG["opening_range_minutes"] // 5 + 2:
        return signals

    or_bars = CONFIG["opening_range_minutes"] // 5  # e.g., 6 bars for 30 min
    opening_range = df.iloc[:or_bars]
    or_high = opening_range["high"].max()
    or_low = opening_range["low"].min()
    or_range = or_high - or_low

    if or_range <= 0:
        return signals

    # Breakout thresholds with buffer
    long_threshold = or_high * (1 + CONFIG["breakout_buffer_pct"])
    short_threshold = or_low * (1 - CONFIG["breakout_buffer_pct"])

    earliest = CONFIG["earliest_entry_bar"]
    latest = min(CONFIG["latest_entry_bar"], bars_per_day - 1)

    for i in range(earliest, latest):
        bar = df.iloc[i]

        # Volume confirmation
        vol_confirmed = bar["volume"] > CONFIG["volume_threshold"] * bar.get("vol_sma", 0)
        if not vol_confirmed:
            continue

        atr = bar.get("atr", 0)
        if atr <= 0:
            continue

        # Long breakout
        if CONFIG["allow_long"] and bar["close"] > long_threshold:
            signals.append({
                "direction": "LONG",
                "bar_idx": i,
                "entry_price": bar["close"],
                "stop_loss": bar["close"] - CONFIG["stop_loss_atr_mult"] * atr,
                "take_profit": bar["close"] + CONFIG["take_profit_atr_mult"] * atr,
                "atr": atr,
            })

        # Short breakout
        if CONFIG["allow_short"] and bar["close"] < short_threshold:
            signals.append({
                "direction": "SHORT",
                "bar_idx": i,
                "entry_price": bar["close"],
                "stop_loss": bar["close"] + CONFIG["stop_loss_atr_mult"] * atr,
                "take_profit": bar["close"] - CONFIG["take_profit_atr_mult"] * atr,
                "atr": atr,
            })

    return signals


def simulate_trade(df: pd.DataFrame, signal: dict, symbol: str) -> dict | None:
    """Simulate a single trade from entry to exit.

    The agent can modify exit logic here.
    Returns a trade dict or None if trade was filtered out.
    """
    entry_idx = signal["bar_idx"]
    entry_price = signal["entry_price"]
    stop_loss = signal["stop_loss"]
    take_profit = signal["take_profit"]
    direction = signal["direction"]
    is_long = direction == "LONG"

    # Position sizing based on risk
    equity = 25000.0  # Starting equity (simplified — no compounding)
    risk_dollars = equity * CONFIG["risk_per_trade_pct"]
    risk_per_share = abs(entry_price - stop_loss)
    if risk_per_share <= 0:
        return None
    quantity = min(risk_dollars / risk_per_share, equity * 0.3 / entry_price)
    if quantity < 1:
        return None

    # Walk forward bar by bar
    for i in range(entry_idx + 1, len(df)):
        bar = df.iloc[i]

        if is_long:
            # Check stop loss (hit low)
            if bar["low"] <= stop_loss:
                return _make_trade(df, symbol, direction, entry_idx, i,
                                   entry_price, stop_loss, quantity, "STOP_LOSS")
            # Check take profit (hit high)
            if bar["high"] >= take_profit:
                return _make_trade(df, symbol, direction, entry_idx, i,
                                   entry_price, take_profit, quantity, "TAKE_PROFIT")
        else:
            # Check stop loss (hit high)
            if bar["high"] >= stop_loss:
                return _make_trade(df, symbol, direction, entry_idx, i,
                                   entry_price, stop_loss, quantity, "STOP_LOSS")
            # Check take profit (hit low)
            if bar["low"] <= take_profit:
                return _make_trade(df, symbol, direction, entry_idx, i,
                                   entry_price, take_profit, quantity, "TAKE_PROFIT")

    # EOD close — exit at last bar's close
    if CONFIG["close_eod"]:
        last_bar = df.iloc[-1]
        return _make_trade(df, symbol, direction, entry_idx, len(df) - 1,
                           entry_price, last_bar["close"], quantity, "EOD")

    return None


def _make_trade(df, symbol, direction, entry_idx, exit_idx,
                entry_price, exit_price, quantity, exit_reason):
    """Helper to construct a trade dict."""
    return {
        "symbol": symbol,
        "direction": direction,
        "entry_price": entry_price,
        "exit_price": exit_price,
        "quantity": quantity,
        "entry_time": str(df.index[entry_idx]),
        "exit_time": str(df.index[exit_idx]),
        "exit_reason": exit_reason,
    }


# ══════════════════════════════════════════════════════════════════════════
# BACKTEST RUNNER — the agent should NOT modify this section
# ══════════════════════════════════════════════════════════════════════════

def run_backtest(data: dict[str, pd.DataFrame]) -> list[dict]:
    """Run the strategy across all symbols and all days in the dataset."""
    all_trades = []

    for symbol in CONFIG["symbols"]:
        if symbol not in data:
            continue

        df = data[symbol]
        df = compute_indicators(df)

        # Group by trading day
        df["trade_date"] = df.index.date
        for date, day_df in df.groupby("trade_date"):
            if len(day_df) < 10:  # Skip incomplete days
                continue

            signals = generate_signals(day_df, symbol)

            # Limit concurrent positions
            trades_today = 0
            for signal in signals:
                if trades_today >= CONFIG["max_positions"]:
                    break
                trade = simulate_trade(day_df, signal, symbol)
                if trade:
                    all_trades.append(trade)
                    trades_today += 1

    return all_trades


def main():
    """Main entry point — fetch data, run backtest, print results."""
    print("=== autoresearch-trading: Strategy Backtest ===\n")

    # Fetch data
    data = fetch_ibkr_data()
    if not data:
        print("ERROR: No data available.")
        sys.exit(1)

    # Split into train and eval
    train_data, eval_data = split_data(data)

    # Run on train data (in-sample)
    print(f"\n--- In-Sample Backtest ({len(train_data)} symbols) ---")
    train_trades = run_backtest(train_data)
    train_metrics = evaluate(train_trades)
    print_results(train_metrics, "TRAIN (in-sample)")

    # Run on eval data (out-of-sample)
    print(f"\n--- Out-of-Sample Backtest ({len(eval_data)} symbols) ---")
    eval_trades = run_backtest(eval_data)
    eval_metrics = evaluate(eval_trades)
    print_results(eval_metrics, "EVAL (out-of-sample)")

    # The key metric for the experiment loop
    print(f"\n--- FINAL ---")
    print(f"score: {eval_metrics['score']}")
    print(f"win_rate: {eval_metrics['win_rate']}")
    print(f"profit_factor: {eval_metrics['profit_factor']}")
    print(f"total_trades: {eval_metrics['total_trades']}")
    print(f"total_pnl: {eval_metrics['total_pnl']}")


if __name__ == "__main__":
    main()
