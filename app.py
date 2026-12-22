import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
from engine import add_signals, simulate, drawdown, rolling_windows

# Page Configuration
st.set_page_config(
    page_title="Continuous Multi-Indicator Tranche Backtester",
    page_icon="📈",
    layout="wide"
)

st.title("📈 Continuous 3-Tranche Investment Backtester")
st.markdown("Simulate continuous monthly capital deposits and tranche entries whenever indicator conditions trigger.")

# --- SIDEBAR CONTROLS ---
st.sidebar.header("1. Asset & Date Selection")

TICKER_LIST = [
    "SPY", "QQQ", "VOO", "IVV", "VTI", 
    "AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "TSLA",
    "E26.SI", "D05.SI", "BTC-USD", "ETH-USD"
]

selected_ticker = st.sidebar.selectbox("Select Asset Ticker:", TICKER_LIST)
custom_ticker = st.sidebar.text_input("Or enter custom ticker (e.g., META, AAPL):", value="").strip().upper()
ticker_symbol = custom_ticker if custom_ticker else selected_ticker

col_s1, col_s2 = st.sidebar.columns(2)
start_date = col_s1.date_input("Start Date", value=datetime.today() - timedelta(days=730))
end_date = col_s2.date_input("End Date", value=datetime.today())

st.sidebar.header("2. Capital & Cashflow Model")
initial_capital = st.sidebar.number_input("Initial Starting Lump Sum ($)", value=10000, step=1000)
monthly_contribution = st.sidebar.number_input("Monthly Contribution ($/month)", value=1000, step=100)

st.sidebar.header("3. Strategy & Indicator Setup")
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

if start_date >= end_date:
    st.error("Date Error: Start Date must be earlier than End Date.")
    st.stop()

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
usable = full.iloc[warmup:]
df = usable[(usable.index >= pd.Timestamp(start_date)) & (usable.index <= pd.Timestamp(end_date))].copy()

if len(df) < 2:
    st.error(f"Not enough data for '{ticker_symbol}' between {start_date} and {end_date}.")
    st.stop()

tab_single, tab_rolling = st.tabs(["Selected dates", "Every start date"])

with tab_single:
    result = simulate(df, initial_capital, monthly_contribution)
    total_invested_capital = result["invested"]
    df["Portfolio_Value"] = result["value"]
    df["DCA_Value"] = result["bench"]
    df["Cash_Reserve"] = result["cash"]
    df["Drawdown"] = drawdown(result["value"], result["deposits"])
    dca_drawdown = drawdown(result["bench"], result["deposits"]).min()
    execution_log = [{
        "Date_Obj": df.index[t["i"]],
        "Date": df.index[t["i"]].strftime("%Y-%m-%d"),
        "Action": f"Tranche {t['tranche']}",
        "Price": f"${t['price']:,.2f}",
        "Amount Invested": f"${t['amount']:,.2f}",
        "Remaining Cash": f"${t['cash']:,.2f}",
    } for t in result["trades"]]

    max_drawdown = df["Drawdown"].min()

    # --- KPI METRICS ---
    final_tranche_val = df['Portfolio_Value'].iloc[-1]
    final_dca_val = df['DCA_Value'].iloc[-1]
    final_cash_reserve = df['Cash_Reserve'].iloc[-1]
    
    tranche_return = ((final_tranche_val / total_invested_capital) - 1) * 100
    dca_return = ((final_dca_val / total_invested_capital) - 1) * 100

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Strategy Value", f"${final_tranche_val:,.2f}", f"{tranche_return:+.2f}%")
    m2.metric("Standard Monthly DCA Value", f"${final_dca_val:,.2f}", f"{dca_return:+.2f}%")
    m3.metric("Total Capital Deposited", f"${total_invested_capital:,.2f}")
    m4.metric("Uninvested Cash Reserve", f"${final_cash_reserve:,.2f}")

    # --- INTERACTIVE PLOTLY CHART ---
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.08, row_heights=[0.7, 0.3])

    # Portfolio Performance
    fig.add_trace(go.Scatter(x=df.index, y=df['Portfolio_Value'], name="Tranche Strategy", line=dict(color="#2563eb", width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df['DCA_Value'], name="Standard Monthly DCA", line=dict(color="#94a3b8", dash="dash")), row=1, col=1)

    # Executed Tranche Buy Annotations
    for log in execution_log:
        trade_date = log["Date_Obj"]
        trade_label = log["Action"]
        if trade_date in df.index:
            fig.add_annotation(
                x=trade_date, 
                y=df.loc[trade_date, 'Portfolio_Value'], 
                text=f"<b>{trade_label}</b>", 
                showarrow=True, 
                arrowhead=2, 
                row=1, col=1
            )

    # Indicator or Cash Reserve Tracking
    if indicator_choice == "RSI (Relative Strength Index)":
        fig.add_trace(go.Scatter(x=df.index, y=df['Indicator'], name="RSI", line=dict(color="#8b5cf6")), row=2, col=1)
        fig.add_hline(y=t1_thresh, line_dash="dot", line_color="orange", row=2, col=1)
        fig.add_hline(y=t3_thresh, line_dash="dot", line_color="red", row=2, col=1)

    elif indicator_choice == "Moving Average Crossover (MA)":
        fig.add_trace(go.Scatter(x=df.index, y=df['Close'], name="Price", line=dict(color="#000000")), row=2, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['Short_MA'], name="Short MA", line=dict(color="#f59e0b")), row=2, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df['Long_MA'], name="Long MA", line=dict(color="#ef4444")), row=2, col=1)

    fig.update_layout(height=600, title_text=f"{ticker_symbol} Continuous Backtest Performance", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # --- PERFORMANCE & RISK METRICS ---
    st.markdown("---")
    st.subheader("📊 Risk & Drawdown Metrics")
    
    col_d1, col_d2, col_d3 = st.columns(3)
    col_d1.metric("Max Portfolio Drawdown", f"{max_drawdown:.2f}%")
    col_d1.caption(f"Monthly DCA: {dca_drawdown:.2f}%. New deposits are excluded from both.")
    col_d2.metric("Total Trades Executed", f"{len(execution_log)} Tranches")
    col_d3.metric("Ending Cash Reserve", f"${final_cash_reserve:,.2f}")

    # Drawdown Chart
    st.markdown("##### Portfolio Drawdown Over Time (%)")
    st.area_chart(df['Drawdown'])

    # --- EXECUTION LOG TABLE ---
    st.markdown("---")
    st.subheader("📜 Tranche Execution Log")
    
    if execution_log:
        trade_df = pd.DataFrame(execution_log).drop(columns=["Date_Obj"])
        st.dataframe(trade_df, use_container_width=True)
    else:
        st.info("No tranche entries were triggered during this period based on your indicator thresholds.")


with tab_rolling:
    st.markdown("The same rules and deposits, started on many different dates across the ticker's whole history. "
                "The Start Date and End Date in the sidebar are not used here.")
    months = st.slider("Length of each test (months)", 6, 120, 24, step=6)
    windows = rolling_windows(full, warmup, months, initial_capital, monthly_contribution)

    if windows.empty:
        st.info("Not enough history for a test of this length. Choose a shorter one.")
    else:
        gap = windows["strategy"] - windows["dca"]
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Start dates tested", f"{len(windows)}")
        k2.metric("Tranche beat DCA", f"{(gap > 0).mean() * 100:.0f}%")
        k3.metric("Median gap", f"{gap.median():+.2f} pts")
        k4.metric("Avg cash left uninvested", f"{windows['cash_pct'].mean():.0f}%")

        summary = pd.DataFrame({
            "Tranche Strategy": [windows["strategy"].median(), windows["strategy"].quantile(0.05),
                                 windows["strategy"].min(), windows["strategy_dd"].median()],
            "Monthly DCA": [windows["dca"].median(), windows["dca"].quantile(0.05),
                            windows["dca"].min(), windows["dca_dd"].median()],
        }, index=["Median return %", "Worst 5% return %", "Worst return %", "Median max drawdown %"])
        st.dataframe(summary.style.format("{:.2f}"), use_container_width=True)

        fig_gap = go.Figure(go.Scatter(x=windows["start"], y=gap, name="Tranche minus DCA", line=dict(color="#2563eb")))
        fig_gap.add_hline(y=0, line_dash="dot", line_color="gray")
        fig_gap.update_layout(height=380, title_text="Return gap by start date (above zero = tranche ahead)",
                              yaxis_title="Percentage points", hovermode="x unified")
        st.plotly_chart(fig_gap, use_container_width=True)
        st.caption("Start dates are about a month apart and their windows overlap, so they are not independent tests. "
                   "Uninvested cash earns no interest here. Past results do not predict future results.")
