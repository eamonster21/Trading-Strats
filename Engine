"""Backtest logic for the tranche app (no Streamlit code here, so it can be tested on its own)."""
import numpy as np
import pandas as pd


def wilder_rsi(close, period):
    """RSI with Wilder smoothing (the usual default on charting platforms)."""
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta).clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rsi = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    return rsi.mask((loss == 0) & gain.notna(), 100.0)


def add_signals(df, choice, params):
    """Add indicator columns, tranche signals and the cycle-reset signal.

    Every value on a given day uses only that day and earlier days.
    Returns (frame, warmup_rows) where warmup_rows is how many rows to skip before trusting signals.
    """
    df = df.copy()
    close = df["Close"]

    if choice.startswith("RSI"):
        period = params["rsi_period"]
        df["Indicator"] = wilder_rsi(close, period)
        df["Signal_T1"] = df["Indicator"] <= params["t1"]
        df["Signal_T2"] = df["Indicator"] <= params["t2"]
        df["Signal_T3"] = df["Indicator"] <= params["t3"]
        df["Reset"] = df["Indicator"] > params["t1"] + 5
        warmup = period * 10

    elif choice.startswith("MACD"):
        fast = close.ewm(span=params["fast"], adjust=False).mean()
        slow = close.ewm(span=params["slow"], adjust=False).mean()
        df["MACD"] = fast - slow
        df["Signal_Line"] = df["MACD"].ewm(span=params["signal"], adjust=False).mean()
        df["Histogram"] = df["MACD"] - df["Signal_Line"]
        # Lowest MACD of the previous 252 days only (no peeking at the future)
        past_low = df["MACD"].rolling(252, min_periods=60).min().shift(1)
        df["Signal_T1"] = (df["Histogram"] < 0) & (df["Histogram"] > df["Histogram"].shift(1))
        df["Signal_T2"] = (df["MACD"] < 0) & (df["MACD"] > df["Signal_Line"])
        df["Signal_T3"] = (df["MACD"] < 0) & (df["MACD"] <= past_low * 0.5)
        # New cycle once momentum is back above zero
        df["Reset"] = (df["MACD"] > 0) & (df["Histogram"] > 0)
        warmup = max(params["slow"] * 3 + params["signal"], 61)

    else:
        short, long_ = params["short"], params["long"]
        if params["ma_type"].startswith("SMA"):
            df["Short_MA"] = close.rolling(short).mean()
            df["Long_MA"] = close.rolling(long_).mean()
            warmup = max(short, long_)
        else:
            df["Short_MA"] = close.ewm(span=short, adjust=False).mean()
            df["Long_MA"] = close.ewm(span=long_, adjust=False).mean()
            warmup = max(short, long_) * 3
        df["Signal_T1"] = close <= df["Short_MA"]
        df["Signal_T2"] = close <= df["Long_MA"]
        df["Signal_T3"] = close <= df["Long_MA"] * 0.95
        # New cycle once price is back above both averages
        df["Reset"] = (close > df["Short_MA"]) & (close > df["Long_MA"])

    return df, warmup


def simulate(df, initial, monthly, cooldown=3):
    """Run the tranche rule and the monthly-DCA benchmark over every row of df.

    Each cycle splits the cash into three: 1/3 of it, then 1/2 of the rest, then all of the rest
    (deposits made mid-cycle are included), so three buys deploy 100%.
    """
    close = df["Close"].to_numpy(dtype=float)
    month = (df.index.year * 12 + df.index.month).to_numpy()
    signals = [df[c].to_numpy(dtype=bool) for c in ("Signal_T1", "Signal_T2", "Signal_T3")]
    reset = df["Reset"].to_numpy(dtype=bool)

    n = len(close)
    value, bench, cash_hist, deposits = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    cash, shares, invested = float(initial), 0.0, float(initial)
    bench_shares = initial / close[0]
    tranche, wait, current_month = 0, 0, month[0]
    trades = []

    for i in range(n):
        price = close[i]
        if month[i] != current_month:
            current_month = month[i]
            cash += monthly
            invested += monthly
            deposits[i] = monthly
            bench_shares += monthly / price
        if reset[i]:
            tranche = 0
        if wait > 0:
            wait -= 1
        if cash > 10 and wait == 0 and tranche < 3 and signals[tranche][i]:
            amount = cash / (3 - tranche)
            shares += amount / price
            cash -= amount
            tranche += 1
            wait = cooldown
            trades.append({"i": i, "tranche": tranche, "price": price, "amount": amount, "cash": cash})
        value[i] = cash + shares * price
        bench[i] = bench_shares * price
        cash_hist[i] = cash

    return {"value": value, "bench": bench, "cash": cash_hist, "deposits": deposits,
            "invested": invested, "trades": trades}


def drawdown(values, deposits):
    """Drawdown (%) with new deposits removed, so adding money cannot hide a loss."""
    growth = np.ones(len(values))
    for i in range(1, len(values)):
        step = (values[i] - deposits[i]) / values[i - 1] if values[i - 1] > 0 else 1.0
        growth[i] = growth[i - 1] * step
    return (growth / np.maximum.accumulate(growth) - 1) * 100


def rolling_windows(df, warmup, months, initial, monthly, step=21):
    """Run the same rules from many start dates; one row per window of `months` calendar months."""
    rows = []
    last_date = df.index[-1]
    for start in range(warmup, len(df), step):
        end_date = df.index[start] + pd.DateOffset(months=months)
        if end_date > last_date:
            break
        end = df.index.searchsorted(end_date, side="right")
        r = simulate(df.iloc[start:end], initial, monthly)
        if r["invested"] <= 0:
            continue
        rows.append({
            "start": df.index[start],
            "strategy": (r["value"][-1] / r["invested"] - 1) * 100,
            "dca": (r["bench"][-1] / r["invested"] - 1) * 100,
            "strategy_dd": drawdown(r["value"], r["deposits"]).min(),
            "dca_dd": drawdown(r["bench"], r["deposits"]).min(),
            "cash_pct": r["cash"][-1] / r["value"][-1] * 100,
        })
    return pd.DataFrame(rows)
