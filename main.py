import yfinance as yf
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def calculate_rsi(data, window=14):
    """Calculates the Relative Strength Index (RSI)."""
    delta = data['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def run_3_tranche_backtest(ticker_symbol, start_date, end_date, total_budget=10000):
    """
    Simulates a 3-tranche RSI accumulation strategy over 30-day windows.
    - Tranche 1: Deploys 33.3% when RSI <= 30
    - Tranche 2: Deploys 33.3% when RSI <= 25 (or after 10 days)
    - Tranche 3: Deploys 33.4% when RSI <= 20 (or at end of 30-day window)
    """
    print(f"Fetching historical data for {ticker_symbol}...")
    df = yf.download(ticker_symbol, start=start_date, end=end_date)
    
    if df.empty:
        raise ValueError("No data returned. Check the ticker symbol and date range.")
    
    df['RSI'] = calculate_rsi(df)
    df = df.dropna()

    cash = total_budget
    shares_owned = 0
    tranches_deployed = 0
    tranche_size = total_budget / 3
    days_in_window = 0
    
    portfolio_history = []

    for index, row in df.iterrows():
        price = row['Close'].item()
        rsi = row['RSI'].item()
        
        # Increment tracking window
        if tranches_deployed > 0:
            days_in_window += 1

        # Tranche 1 Entry
        if tranches_deployed == 0 and rsi <= 30:
            bought = tranche_size / price
            shares_owned += bought
            cash -= tranche_size
            tranches_deployed = 1
            days_in_window = 1
            print(f"[{index.strftime('%Y-%m-%d')}] Tranche 1 Executed @ ${price:.2f} (RSI: {rsi:.1f})")

        # Tranche 2 Entry
        elif tranches_deployed == 1 and (rsi <= 25 or days_in_window >= 10):
            bought = tranche_size / price
            shares_owned += bought
            cash -= tranche_size
            tranches_deployed = 2
            print(f"[{index.strftime('%Y-%m-%d')}] Tranche 2 Executed @ ${price:.2f} (RSI: {rsi:.1f})")

        # Tranche 3 Entry
        elif tranches_deployed == 2 and (rsi <= 20 or days_in_window >= 30):
            bought = cash  # Deploy remaining cash balance
            shares_owned += bought / price
            cash = 0
            tranches_deployed = 3
            print(f"[{index.strftime('%Y-%m-%d')}] Tranche 3 Executed @ ${price:.2f} (RSI: {rsi:.1f})")

        # Track daily total value
        current_value = cash + (shares_owned * price)
        portfolio_history.append(current_value)

    df['Portfolio_Value'] = portfolio_history
    
    # Benchmarks
    initial_price = df['Close'].iloc[0].item()
    df['Lump_Sum_Value'] = (total_budget / initial_price) * df['Close']

    # Performance Summary
    final_tranche_val = df['Portfolio_Value'].iloc[-1]
    final_lump_val = df['Lump_Sum_Value'].iloc[-1]
    
    print("\n" + "="*40)
    print(f"RESULTS FOR {ticker_symbol}")
    print("="*40)
    print(f"Initial Capital:        ${total_budget:,.2f}")
    print(f"3-Tranche Strategy Val: ${final_tranche_val:,.2f} ({((final_tranche_val/total_budget)-1)*100:.2f}%)")
    print(f"Lump Sum Buy Value:     ${final_lump_val:,.2f} ({((final_lump_val/total_budget)-1)*100:.2f}%)")
    print(f"Total Tranches Deployed: {tranches_deployed}/3")
    print("="*40)

    # Plot Chart
    plt.figure(figsize=(12, 6))
    plt.plot(df.index, df['Portfolio_Value'], label='3-Tranche RSI Strategy', color='#2563eb', linewidth=2)
    plt.plot(df.index, df['Lump_Sum_Value'], label='Lump Sum Entry', color='#94a3b8', linestyle='--')
    plt.title(f'{ticker_symbol} - 3-Tranche RSI Strategy vs Lump Sum')
    plt.xlabel('Date')
    plt.ylabel('Portfolio Value ($)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('backtest_result.png')
    print("Saved chart to backtest_result.png")

if __name__ == "__main__":
    # Customize parameters here
    TICKER = "AAPL"
    START_DATE = "2023-01-01"
    END_DATE = "2024-01-01"
    CAPITAL = 10000

    run_3_tranche_backtest(TICKER, START_DATE, END_DATE, CAPITAL)
