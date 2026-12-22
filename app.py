import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import timedelta
from engine import (add_signals, add_features, simulate, drawdown, rolling_windows,
                    STRATEGIES, DCA, TRANCHE)

# Page Configuration
st.set_page_config(
    page_title="Strategy Backtester",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Strategy Backtester vs DCA")
st.markdown("Every strategy gets the same money on the same days. Drag the period slider and all charts follow.")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Asset")

TICKER_LIST = [
    "SPY", "QQQ", "VOO", "IVV", "VTI", 
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA",
    "E26.SI", "D05.SI", "BTC-USD", "ETH-USD"
]

selected_ticker = st.sidebar.selectbox("Select Asset Ticker:", TICKER_LIST)
custom_ticker = st.sidebar.text_input("Or enter custom ticker (e.g., META, AAPL):", value="").strip().upper()
ticker_symbol = custom_ticker if custom_ticker else selected_ticker

st.sidebar.header("2. Capital & Cashflow Model")
initial_capital = st.sidebar.number_input("Initial Starting Lump Sum ($)", value=10000, step=1000)
monthly_contribution = st.sidebar.number_input("Monthly Contribution ($/month)", value=1000, step=100)
cash_rate = st.sidebar.slider("Interest on idle cash (% a year)", 0.0, 8.0, 3.0, 0.25) / 100

st.sidebar.header("3. Your Tranche Rule")
indicator_choice = st.sidebar.selectbox(
    "Primary Technical Indicator",
    ["RSI (Relative Strength Index)", "MACD (Moving Average Convergence Divergence)", "Moving Average Crossover (MA)"]
)

# Indicator Parameters
if indicator_choice == "RSI (Relative Strength Index)":
    rsi_period = st.sidebar.slider("RSI Period", min_value=5, max_value=30, value=14)
    t1_thresh = st.sidebar.slider("Tranche 1 Trigger (RSI <=)", 10, 45, 30)
    t2_thresh = st.sidebar.slider("Tranche 2 Trigger (RSI <=)", 10, 40, 25)
    t3_thresh = st.sidebar.slider("Tranche 3 Trigger (RSI <=)", 5, 35, 20)

elif indicator_choice == "MACD (Moving Average Convergence Divergence)":
    fast_period = st.sidebar.number_input("Fast EMA", value=12)
    slow_period = st.sidebar.number_input("Slow EMA", value=26)
    signal_period = st.sidebar.number_input("Signal Line", value=9)

elif indicator_choice == "Moving Average Crossover (MA)":
    ma_type = st.sidebar.radio("MA Type", ["SMA (Simple)", "EMA (Exponential)"])
    short_ma = st.sidebar.slider("Short MA Period", 5, 50, 20)
    long_ma = st.sidebar.slider("Long MA Period", 20, 200, 50)


st.sidebar.header("4. Other Strategies")
trend_len = st.sidebar.slider("Trend average (days)", 50, 300, 200, 10)
reserve = st.sidebar.slider("Dip reserve: % of each deposit held back", 10, 100, 30, 5) / 100
dip = st.sidebar.slider("Dip reserve: buy when this % below 1-year high", 5, 40, 10, 1) / 100
leverage = st.sidebar.slider("Leverage for leveraged strategies", 1.0, 3.0, 2.0, 0.25)
leverage_cost = st.sidebar.slider("Yearly cost of leverage (%: fees + borrowing)", 0.0, 12.0, 5.0, 0.5) / 100

# Indicator settings passed to the engine
if indicator_choice == "RSI (Relative Strength Index)":
    params = {"rsi_period": rsi_period, "t1": t1_thresh, "t2": t2_thresh, "t3": t3_thresh}
elif indicator_choice == "MACD (Moving Average Convergence Divergence)":
    params = {"fast": int(fast_period), "slow": int(slow_period), "signal": int(signal_period)}
else:
    params = {"ma_type": ma_type, "short": short_ma, "long": long_ma}


# --- DATA FETCHING & VALIDATION ---
@st.cache_data(ttl=3600)
def load_data(ticker):
    # Full history, so indicators are warmed up before the start date and the rolling test has data
    df = yf.download(ticker, period="max", auto_adjust=True, progress=False)

    if df.empty:
        return pd.DataFrame()

    if isinstance(df.columns, pd.MultiIndex):
        try:
            df = df.xs(ticker, axis=1, level=1)
        except KeyError:
            df = df.droplevel(1, axis=1)

    df.columns = [str(col).capitalize() for col in df.columns]
    return df.dropna(subset=["Close"])

if initial_capital <= 0 and monthly_contribution <= 0:
    st.error("Enter a starting lump sum or a monthly contribution above zero.")
    st.stop()

try:
    history = load_data(ticker_symbol)
    if history.empty or "Close" not in history.columns:
        history = None
except Exception as e:
    st.error(f"Could not download data: {e}")
    history = None

if history is None:
    st.error(f"No price data returned for '{ticker_symbol}'.")
    st.stop()

full, warmup = add_signals(history, indicator_choice, params)
full = add_features(full, trend_len, leverage, leverage_cost)
usable = full.iloc[max(warmup, trend_len):]

if len(usable) < 30:
    st.error(f"'{ticker_symbol}' does not have enough history for these indicator settings.")
    st.stop()

# --- ONE DRAGGABLE PERIOD THAT DRIVES EVERY CHART ---
first_day, last_day = usable.index[0].date(), usable.index[-1].date()
default_start = max(first_day, (usable.index[-1] - pd.DateOffset(years=10)).date())
start_date, end_date = st.slider(
    "Period (drag either end)", min_value=first_day, max_value=last_day,
    value=(default_start, last_day), step=timedelta(days=1), format="DD MMM YYYY",
    key=f"period_{ticker_symbol}_{first_day}")

df = usable[(usable.index >= pd.Timestamp(start_date)) & (usable.index <= pd.Timestamp(end_date))]
if len(df) < 30:
    st.warning("Drag the period wider: at least 30 trading days are needed.")
    st.stop()

period_label = f"{df.index[0]:%d %b %Y} to {df.index[-1]:%d %b %Y}"
st.caption(f"{ticker_symbol}: {period_label} ({len(df):,} trading days)")

names = st.multiselect("Strategies to compare", STRATEGIES, default=STRATEGIES)
if DCA not in names:
    names = [DCA] + names  # always keep the benchmark

options = {"cash_rate": cash_rate, "reserve": reserve, "dip": dip}
COLORS = dict(zip(STRATEGIES, ["#94a3b8", "#2563eb", "#f59e0b", "#10b981", "#ef4444", "#8b5cf6"]))


def line(x, y, name):
    return go.Scatter(x=x, y=y, name=name, line=dict(color=COLORS[name], width=2, dash="dash" if name == DCA else "solid"))


def style(fig, title, height=450, y_title=None):
    fig.update_layout(title_text=title, height=height, hovermode="x unified", yaxis_title=y_title,
                      legend=dict(orientation="h", y=-0.15))
    return fig


@st.cache_data(show_spinner="Testing every start date...")
def cached_windows(frame, names, months, initial, monthly, cash_rate, reserve, dip):
    return rolling_windows(frame, list(names), months, initial, monthly,
                           cash_rate=cash_rate, reserve=reserve, dip=dip)


tab_compare, tab_rolling, tab_tranche = st.tabs(["Compare", "Every start date", "Tranche details"])

with tab_compare:
    results = {n: simulate(df, n, initial_capital, monthly_contribution, **options) for n in names}
    drawdowns = {n: drawdown(r["value"], r["deposits"]) for n, r in results.items()}
    invested = results[DCA]["invested"]
    dca_final = results[DCA]["value"][-1]

    st.metric("Total capital deposited", f"${invested:,.0f}")
    table = pd.DataFrame([{
        "Strategy": n,
        "Final value $": r["value"][-1],
        "Return on deposits %": (r["value"][-1] / r["invested"] - 1) * 100,
        "Versus DCA $": r["value"][-1] - dca_final,
        "Max drawdown %": drawdowns[n].min(),
        "Cash at end $": r["cash"][-1],
        "Trades": len(r["trades"]),
    } for n, r in results.items()]).set_index("Strategy").sort_values("Final value $", ascending=False)
    st.dataframe(table.style.format("{:,.1f}"), use_container_width=True)

    fig = go.Figure([line(df.index, results[n]["value"], n) for n in names])
    st.plotly_chart(style(fig, f"Portfolio value, {period_label}", 500, "$"), use_container_width=True)

    fig_dd = go.Figure([line(df.index, drawdowns[n], n) for n in names])
    st.plotly_chart(style(fig_dd, f"Drawdown, {period_label}", 380, "%"), use_container_width=True)
    st.caption("Leveraged strategies are simulated from daily moves, not from a real fund. They can lose most of "
               "their value in a crash. Trend filters are checked once a month.")

with tab_rolling:
    st.markdown(f"The same rules started about once a month **inside your selected period** ({period_label}).")
    months = st.slider("Length of each test (months, drag)", 6, 240, 36, step=6)
    windows = cached_windows(df, tuple(names), months, initial_capital, monthly_contribution, cash_rate, reserve, dip)

    if windows.empty:
        st.info("The selected period is shorter than one test. Drag the period wider or shorten the test length.")
    else:
        wide = windows.pivot(index="start", columns="strategy", values="ret")
        dds = windows.pivot(index="start", columns="strategy", values="max_dd")
        summary = pd.DataFrame([{
            "Strategy": n,
            "Beat DCA % of starts": (wide[n] > wide[DCA]).mean() * 100 if n != DCA else np.nan,
            "Median gap vs DCA (pts)": (wide[n] - wide[DCA]).median(),
            "Median return %": wide[n].median(),
            "Worst 5% return %": wide[n].quantile(0.05),
            "Worst max drawdown %": dds[n].min(),
        } for n in names]).set_index("Strategy")
        st.metric("Start dates tested", f"{len(wide)}")
        st.dataframe(summary.style.format("{:,.1f}", na_rep="benchmark"), use_container_width=True)

        fig_gap = go.Figure([line(wide.index, wide[n] - wide[DCA], n) for n in names if n != DCA])
        fig_gap.add_hline(y=0, line_dash="dot", line_color="gray")
        st.plotly_chart(style(fig_gap, f"Return minus DCA, by start date ({months}-month tests)", 420, "points"),
                        use_container_width=True)
        st.caption("Above zero means the strategy finished ahead of DCA. Windows overlap, so they are not independent.")

with tab_tranche:
    r = simulate(df, TRANCHE, initial_capital, monthly_contribution, **options)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.65, 0.35])
    fig.add_trace(go.Scatter(x=df.index, y=df["Close"], name="Price", line=dict(color="#64748b")), row=1, col=1)
    buys = [t["i"] for t in r["trades"]]
    fig.add_trace(go.Scatter(x=df.index[buys], y=df["Close"].iloc[buys], mode="markers", name="Tranche buy",
                             marker=dict(color="#2563eb", size=10, symbol="triangle-up")), row=1, col=1)

    if indicator_choice == "RSI (Relative Strength Index)":
        fig.add_trace(go.Scatter(x=df.index, y=df["Indicator"], name="RSI", line=dict(color="#8b5cf6")), row=2, col=1)
        for level, color in ((t1_thresh, "orange"), (t2_thresh, "gray"), (t3_thresh, "red")):
            fig.add_hline(y=level, line_dash="dot", line_color=color, row=2, col=1)
    elif indicator_choice == "MACD (Moving Average Convergence Divergence)":
        fig.add_trace(go.Scatter(x=df.index, y=df["MACD"], name="MACD"), row=2, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["Signal_Line"], name="Signal"), row=2, col=1)
    else:
        fig.add_trace(go.Scatter(x=df.index, y=df["Short_MA"], name="Short MA"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["Long_MA"], name="Long MA"), row=1, col=1)

    st.plotly_chart(style(fig, f"Tranche buys, {period_label}", 600), use_container_width=True)

    if r["trades"]:
        st.dataframe(pd.DataFrame([{
            "Date": df.index[t["i"]].strftime("%Y-%m-%d"),
            "Action": t["label"],
            "Price": f"${t['price']:,.2f}",
            "Amount Invested": f"${t['amount']:,.2f}",
            "Remaining Cash": f"${t['cash']:,.2f}",
        } for t in r["trades"]]), use_container_width=True)
    else:
        st.info("No tranche entries were triggered in this period.")
