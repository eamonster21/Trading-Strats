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


def add_features(df, trend_len, leverage, leverage_cost):
    """Columns used by the comparison strategies. Computed on the full history, using past data only."""
    df = df.copy()
    close = df["Close"]
    df["Trend_MA"] = close.rolling(trend_len).mean()
    df["High_252"] = close.rolling(252, min_periods=1).max()
    # Simulated daily-reset leveraged fund: leverage x daily move, minus fees and borrowing
    days = df.index.to_series().diff().dt.days.fillna(0)
    daily = leverage * close.pct_change().fillna(0) - leverage_cost * days / 365.25
    df["Lev_Price"] = close.iloc[0] * (1 + daily.clip(lower=-0.99)).cumprod()
    return df


DCA = "Monthly DCA"
TRANCHE = "Your tranche rule"
DIP = "DCA + dip reserve"
TREND = "Trend filter"
LEV = "Leveraged DCA"
LEV_TREND = "Leveraged + trend filter"
STRATEGIES = [DCA, TRANCHE, DIP, TREND, LEV, LEV_TREND]


def simulate(df, name, initial, monthly, cash_rate=0.0, reserve=0.3, dip=0.10, cooldown=3):
    """Run one strategy. Every strategy receives the same deposits on the same days.

    Trades happen at that day's close. Idle cash earns `cash_rate` a year.
    """
    close = df["Close"].tolist()
    price = df["Lev_Price"].tolist() if name in (LEV, LEV_TREND) else close
    month = (df.index.year * 12 + df.index.month).tolist()
    gap_days = df.index.to_series().diff().dt.days.fillna(0).tolist()
    ma = df["Trend_MA"].tolist()
    high = df["High_252"].tolist()
    if name == TRANCHE:
        signals = [df[c].tolist() for c in ("Signal_T1", "Signal_T2", "Signal_T3")]
        reset = df["Reset"].tolist()

    n = len(close)
    value, cash_hist, deposits = np.zeros(n), np.zeros(n), np.zeros(n)
    cash, units, invested = float(initial), 0.0, float(initial)
    held_back = 0.0  # dip reserve
    tranche, wait, current_month = 0, 0, month[0]
    trades = []

    def buy(i, amount, label):
        nonlocal cash, units
        if amount <= 0.01:
            return
        units += amount / price[i]
        cash -= amount
        trades.append({"i": i, "label": label, "price": close[i], "amount": amount, "cash": cash})

    for i in range(n):
        if cash > 0 and cash_rate:
            growth = (1 + cash_rate) ** (gap_days[i] / 365.25)
            cash *= growth
            held_back *= growth
        new_money = 0.0
        if i == 0:
            new_money = float(initial)
        elif month[i] != current_month:
            current_month = month[i]
            new_money = float(monthly)
            cash += new_money
            invested += new_money
            deposits[i] = new_money
        month_start = i == 0 or deposits[i] > 0 or month[i] != month[i - 1]

        if name in (DCA, LEV):
            buy(i, cash, "Deposit")
        elif name == DIP:
            if new_money:
                held_back += new_money * reserve
                buy(i, min(cash, new_money * (1 - reserve)), "Deposit")
            if held_back > 0.01 and close[i] <= high[i] * (1 - dip):
                buy(i, min(cash, held_back), "Dip buy")
                held_back = 0.0
        elif name in (TREND, LEV_TREND):
            if month_start:
                if not close[i] < ma[i]:  # also invests if the average is not ready yet
                    buy(i, cash, "Buy")
                elif units > 0:
                    proceeds = units * price[i]
                    cash += proceeds
                    units = 0.0
                    trades.append({"i": i, "label": "Sell", "price": close[i], "amount": proceeds, "cash": cash})
        elif name == TRANCHE:
            if reset[i]:
                tranche = 0
            if wait > 0:
                wait -= 1
            if cash > 10 and wait == 0 and tranche < 3 and signals[tranche][i]:
                buy(i, cash / (3 - tranche), f"Tranche {tranche + 1}")
                tranche += 1
                wait = cooldown
        value[i] = cash + units * price[i]
        cash_hist[i] = cash

    return {"value": value, "cash": cash_hist, "deposits": deposits, "invested": invested, "trades": trades}


def drawdown(values, deposits):
    """Drawdown (%) with new deposits removed, so adding money cannot hide a loss."""
    growth = np.ones(len(values))
    for i in range(1, len(values)):
        step = (values[i] - deposits[i]) / values[i - 1] if values[i - 1] > 0 else 1.0
        growth[i] = growth[i - 1] * step
    return (growth / np.maximum.accumulate(growth) - 1) * 100


def rolling_windows(df, names, months, initial, monthly, step=21, **options):
    """Start the strategies on many dates inside df; one row per (start date, strategy)."""
    rows = []
    for start in range(0, len(df), step):
        end_date = df.index[start] + pd.DateOffset(months=months)
        if end_date > df.index[-1]:
            break
        window = df.iloc[start:df.index.searchsorted(end_date, side="right")]
        for name in names:
            r = simulate(window, name, initial, monthly, **options)
            if r["invested"] <= 0:
                continue
            rows.append({
                "start": df.index[start],
                "strategy": name,
                "ret": (r["value"][-1] / r["invested"] - 1) * 100,
                "max_dd": drawdown(r["value"], r["deposits"]).min(),
            })
    return pd.DataFrame(rows)
