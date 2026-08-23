import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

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


# --- DATA FETCHING & VALIDATION ---
@st.cache_data
def load_data(ticker, start, end):
    adjusted_end = end + timedelta(days=1)
    df = yf.download(ticker, start=start, end=adjusted_end, auto_adjust=True, progress=False)
    
    if df.empty:
        return pd.DataFrame()
        
    if isinstance(df.columns, pd.MultiIndex):
        try:
            df = df.xs(ticker, axis=1, level=1)
        except KeyError:
            df = df.droplevel(1, axis=1)

    df.columns = [str(col).capitalize() for col in df.columns]
    return df

if start_date >= end_date:
    st.error("Date Error: Start Date must be earlier than End Date.")
    st.stop()

try:
    df = load_data(ticker_symbol, start_date, end_date)
    
    if df.empty or 'Close' not in df.columns:
        st.error(f"No valid price data returned for '{ticker_symbol}' between {start_date} and {end_date}.")
        st.stop()

    # Calculate Indicators & Tranche Signal Triggers
    df['Signal_T1'] = False
    df['Signal_T2'] = False
    df['Signal_T3'] = False

    if indicator_choice == "RSI (Relative Strength Index)":
        delta = df['Close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(window=rsi_period).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(window=rsi_period).mean()
        rs = gain / loss
        df['Indicator'] = 100 - (100 / (1 + rs))
        
        df['Signal_T1'] = df['Indicator'] <= t1_thresh
        df['Signal_T2'] = df['Indicator'] <= t2_thresh
        df['Signal_T3'] = df['Indicator'] <= t3_thresh

    elif indicator_choice == "MACD (Moving Average Convergence Divergence)":
        ema_fast = df['Close'].ewm(span=fast_period, adjust=False).mean()
        ema_slow = df['Close'].ewm(span=slow_period, adjust=False).mean()
        df['MACD'] = ema_fast - ema_slow
        df['Signal_Line'] = df['MACD'].ewm(span=signal_period, adjust=False).mean()
        df['Histogram'] = df['MACD'] - df['Signal_Line']
        
        df['Signal_T1'] = (df['Histogram'] < 0) & (df['Histogram'] > df['Histogram'].shift(1))
        df['Signal_T2'] = (df['MACD'] < 0) & (df['MACD'] > df['Signal_Line'])
        df['Signal_T3'] = df['MACD'] < df['MACD'].min() * 0.5

    elif indicator_choice == "Moving Average Crossover (MA)":
        if ma_type == "SMA (Simple)":
            df['Short_MA'] = df['Close'].rolling(window=short_ma).mean()
            df['Long_MA'] = df['Close'].rolling(window=long_ma).mean()
        else:
            df['Short_MA'] = df['Close'].ewm(span=short_ma, adjust=False).mean()
            df['Long_MA'] = df['Close'].ewm(span=long_ma, adjust=False).mean()
            
        df['Signal_T1'] = df['Close'] <= df['Short_MA']
        df['Signal_T2'] = df['Close'] <= df['Long_MA']
        df['Signal_T3'] = df['Close'] <= (df['Long_MA'] * 0.95)

    df = df.dropna()

    # --- CONTINUOUS MULTI-TRANCHE SIMULATION LOGIC ---
    cash_pool = initial_capital
    shares_owned = 0
    
    # Baseline comparison (DCA on day 1 of month vs Lump sum)
    dca_shares = initial_capital / float(df['Close'].iloc[0])
    dca_cash = 0
    
    current_month = None
    tranches_in_current_cycle = 0
    cooldown_days = 0
    
    total_invested_capital = initial_capital
    
    portfolio_history = []
    dca_history = []
    cash_history = []
    execution_log = []

    for index, row in df.iterrows():
        price = float(row['Close'])

        # Add these initializations before your for-loop:
    peak_portfolio_val = initial_capital
    drawdown_history = []
    
    # Inside your existing for-loop:
    for index, row in df.iterrows():
        price = float(row['Close'])
        
        # ... [Your existing monthly capital ingestion logic] ...

        # Continuous Tranche Deployment Logic
        if cash_pool > 10 and cooldown_days == 0:
            tranche_amount = cash_pool / 3
            
            # Tranche 1 Entry
            if tranches_in_current_cycle == 0 and row['Signal_T1']:
                bought = tranche_amount / price
                shares_owned += bought
                cash_pool -= tranche_amount
                tranches_in_current_cycle = 1
                cooldown_days = 3
                # LOG DETAILS: Date, Action, Price, Cash Spent, Remaining Cash
                execution_log.append({
                    "Date": index.strftime('%Y-%m-%d'),
                    "Action": "Tranche 1",
                    "Price": f"${price:,.2f}",
                    "Amount Invested": f"${tranche_amount:,.2f}",
                    "Remaining Cash": f"${cash_pool:,.2f}"
                })

            # Repeat the execution_log.append(...) structure above for Tranche 2 and Tranche 3

        # Track daily total value and peak drawdown
        current_strategy_val = cash_pool + (shares_owned * price)
        
        if current_strategy_val > peak_portfolio_val:
            peak_portfolio_val = current_strategy_val
        
        # Daily Drawdown Calculation (%)
        daily_dd = ((current_strategy_val - peak_portfolio_val) / peak_portfolio_val) * 100
        drawdown_history.append(daily_dd)
        
        # ... [Your existing portfolio_history.append(...) logic] ...

    df['Drawdown'] = drawdown_history
    max_drawdown = df['Drawdown'].min()  # Peak-to-trough max drawdown
        
        # Monthly Capital Ingestion (Triggers on first trading day of new month)
        if current_month != index.month:
            if current_month is not None:  # Exclude day 1 initial deposit
                cash_pool += monthly_contribution
                total_invested_capital += monthly_contribution
                
                # Benchmark DCA executes purchase monthly on 1st trading day
                dca_shares += monthly_contribution / price
                
            current_month = index.month

        # Reset cycle if indicator recovers (e.g., RSI > threshold + 5)
        if indicator_choice == "RSI (Relative Strength Index)":
            if row['Indicator'] > (t1_thresh + 5):
                tranches_in_current_cycle = 0

        if cooldown_days > 0:
            cooldown_days -= 1

        # Continuous Tranche Deployment Logic (Triggers whenever conditions are met)
        if cash_pool > 10 and cooldown_days == 0:
            tranche_amount = cash_pool / 3  # Deploy 1/3 of current accumulated cash pool
            
            # Tranche 1 Entry
            if tranches_in_current_cycle == 0 and row['Signal_T1']:
                bought = tranche_amount / price
                shares_owned += bought
                cash_pool -= tranche_amount
                tranches_in_current_cycle = 1
                cooldown_days = 3  # Prevent multi-buying on identical candles
                execution_log.append((index, "T1 Buy", price))

            # Tranche 2 Entry
            elif tranches_in_current_cycle == 1 and row['Signal_T2']:
                bought = tranche_amount / price
                shares_owned += bought
                cash_pool -= tranche_amount
                tranches_in_current_cycle = 2
                cooldown_days = 3
                execution_log.append((index, "T2 Buy", price))

            # Tranche 3 Entry
            elif tranches_in_current_cycle == 2 and row['Signal_T3']:
                bought = tranche_amount / price
                shares_owned += bought
                cash_pool -= tranche_amount
                tranches_in_current_cycle = 3
                cooldown_days = 3
                execution_log.append((index, "T3 Buy", price))

        # Track daily total value
        current_strategy_val = cash_pool + (shares_owned * price)
        current_dca_val = (dca_shares * price)
        
        portfolio_history.append(current_strategy_val)
        dca_history.append(current_dca_val)
        cash_history.append(cash_pool)

    df['Portfolio_Value'] = portfolio_history
    df['DCA_Value'] = dca_history
    df['Cash_Reserve'] = cash_history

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
    for date, label, p_price in execution_log:
        fig.add_annotation(x=date, y=df.loc[date, 'Portfolio_Value'], text=f"<b>{label}</b>", showarrow=True, arrowhead=2, row=1, col=1)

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

    # --- PERFORMANCE OVERTIME & DRAWDOWN SECTION ---
    st.markdown("---")
    st.subheader("📊 Strategy Performance & Risk Metrics")
    
    col_d1, col_d2, col_d3 = st.columns(3)
    col_d1.metric("Max Portfolio Drawdown", f"{max_drawdown:.2f}%")
    col_d2.metric("Total Trades Executed", f"{len(execution_log)} Tranches")
    col_d3.metric("Ending Cash Reserve", f"${final_cash_reserve:,.2f}")

    # Drawdown Chart
    st.markdown("##### Portfolio Drawdown Over Time (%)")
    st.area_chart(df['Drawdown'])

    # --- EXECUTION LOG TABLE ---
    st.markdown("---")
    st.subheader("📜 Tranche Execution Log")
    
    if execution_log:
        trade_df = pd.DataFrame(execution_log)
        st.dataframe(trade_df, use_container_width=True)
    else:
        st.info("No tranche entries were triggered during this period based on your indicator thresholds.")

except Exception as e:
    st.error(f"Error executing backtest: {e}")
