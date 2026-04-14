import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Trend Following Backtest", layout="wide")
st.title("60-Minute Trend Following Dashboard")

# --- TICKER SELECTION (Equities, Commodities, Currency, Crypto) ---
# Representative tickers across asset classes as requested
TICKERS = {
    'Nifty 50 (Equity)': '^NSEI',
    'S&P 500 (Equity)': '^GSPC',
    'Gold (Commodity)': 'GC=F',
    'Crude Oil (Commodity)': 'CL=F',
    'USD/INR (Currency)': 'INR=X',
    'Bitcoin (Crypto)': 'BTC-USD'
}

st.sidebar.header("Strategy Parameters")
selected_asset = st.sidebar.selectbox("Select Asset to Backtest:", list(TICKERS.keys()))
ticker_symbol = TICKERS[selected_asset]

capital = st.sidebar.number_input("Starting Capital", value=10000000) # Default 1 Cr
risk_factor = st.sidebar.number_input("Risk Factor per Trade", value=0.002, format="%.4f") # 20 bps

# --- STAGE 1: DATA RETRIEVAL & INDICATORS ---
@st.cache_data
def load_data(ticker):
    end_date = datetime.now()
    start_date = end_date - timedelta(days=730) # Last 2 years only
    try:
        df = yf.download(ticker, start=start_date, end=end_date, progress=False)
        if df.empty:
            return None
        
        # Flatten MultiIndex columns if yfinance returns them
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
            
        return df
    except Exception:
        return None

df = load_data(ticker_symbol)

if df is None:
    st.error(f"Failed to fetch data for {selected_asset}. Please try another ticker.")
else:
    # Calculate Indicators
    df['100_DMA'] = df['Close'].rolling(window=100).mean()
    df['50_DMA'] = df['Close'].rolling(window=50).mean()
    df['50_High'] = df['High'].rolling(window=50).max().shift(1)
    df['50_Low'] = df['Low'].rolling(window=50).min().shift(1)

    # 20-day ATR Calculation
    df['H-L'] = df['High'] - df['Low']
    df['H-PC'] = abs(df['High'] - df['Close'].shift(1))
    df['L-PC'] = abs(df['Low'] - df['Close'].shift(1))
    df['TR'] = df[['H-L', 'H-PC', 'L-PC']].max(axis=1)
    df['ATR'] = df['TR'].rolling(window=20).mean()

    # Drop NA to start backtest cleanly
    df.dropna(inplace=True)

    # --- STAGE 2: BACKTEST LOOP ---
    current_capital = capital
    position = 0  # 1 for Long, -1 for Short
    units = 0
    entry_price = 0
    extreme_price = 0 # Highest high for long, lowest low for short
    
    equity_curve = []
    trades = []
    time_in_market_days = 0

    for index, row in df.iterrows():
        # EXIT LOGIC
        if position == 1: # Long Exit
            extreme_price = max(extreme_price, row['High'])
            trailing_stop = extreme_price - (3 * row['ATR'])
            if row['Low'] < trailing_stop:
                exit_price = min(row['Open'], trailing_stop) # Slippage simplified
                pnl = (exit_price - entry_price) * units
                current_capital += pnl
                trades.append({'Type': 'Long', 'Entry': entry_price, 'Exit': exit_price, 'PnL': pnl})
                position, units = 0, 0
            else:
                time_in_market_days += 1

        elif position == -1: # Short Exit
            extreme_price = min(extreme_price, row['Low'])
            trailing_stop = extreme_price + (3 * row['ATR'])
            if row['High'] > trailing_stop:
                exit_price = max(row['Open'], trailing_stop)
                pnl = (entry_price - exit_price) * units
                current_capital += pnl
                trades.append({'Type': 'Short', 'Entry': entry_price, 'Exit': exit_price, 'PnL': pnl})
                position, units = 0, 0
            else:
                time_in_market_days += 1

        # ENTRY LOGIC (Only if not in a position)
        if position == 0:
            # Long Entry
            if row['50_DMA'] > row['100_DMA'] and row['High'] > row['50_High']:
                entry_price = max(row['Open'], row['50_High'])
                units = (current_capital * risk_factor) / row['ATR']
                position = 1
                extreme_price = entry_price
                time_in_market_days += 1
                
            # Short Entry
            elif row['50_DMA'] < row['100_DMA'] and row['Low'] < row['50_Low']:
                entry_price = min(row['Open'], row['50_Low'])
                units = (current_capital * risk_factor) / row['ATR']
                position = -1
                extreme_price = entry_price
                time_in_market_days += 1

        # Record daily equity
        equity_curve.append(current_capital)

    df['Equity'] = equity_curve

    # --- STAGE 3: METRICS & UI ---
    st.subheader(f"Equity Curve: {selected_asset}")
    
    # Plotly Equity Curve
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=df.index, y=df['Equity'], mode='lines', name='Portfolio Value', line=dict(color='blue')))
    fig.update_layout(height=400, margin=dict(l=0, r=0, t=30, b=0), template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    # Calculate Metrics
    total_return = (current_capital / capital) - 1
    days_tested = len(df)
    cagr = ((current_capital / capital) ** (252 / days_tested)) - 1 if days_tested > 0 else 0
    
    # Max Drawdown
    running_max = np.maximum.accumulate(df['Equity'])
    drawdowns = (df['Equity'] - running_max) / running_max
    max_drawdown = drawdowns.min()

    # Trade Stats
    winning_trades = [t for t in trades if t['PnL'] > 0]
    losing_trades = [t for t in trades if t['PnL'] <= 0]
    win_rate = len(winning_trades) / len(trades) if trades else 0
    gross_profit = sum(t['PnL'] for t in winning_trades)
    gross_loss = abs(sum(t['PnL'] for t in losing_trades))
    profit_factor = gross_profit / gross_loss if gross_loss != 0 else float('inf')
    time_in_market_pct = time_in_market_days / days_tested if days_tested > 0 else 0

    # Display Metrics in Columns
    st.subheader("Performance Metrics")
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Total Return", f"{total_return * 100:.2f}%")
    col1.metric("CAGR", f"{cagr * 100:.2f}%")
    col2.metric("Max Drawdown", f"{max_drawdown * 100:.2f}%")
    col2.metric("Win Rate", f"{win_rate * 100:.2f}%")
    col3.metric("Profit Factor", f"{profit_factor:.2f}")
    col3.metric("Total Trades", len(trades))
    col4.metric("Time in Market", f"{time_in_market_pct * 100:.2f}%")

    # Current Signal Output
    st.divider()
    st.subheader("Current Market Signal")
    last_row = df.iloc[-1]
    
    signal = "Neutral (Cash)"
    if last_row['50_DMA'] > last_row['100_DMA']:
        signal = "Filter: Bullish (Looking for Long Breakout)"
        if position == 1: signal = "Currently LONG"
    elif last_row['50_DMA'] < last_row['100_DMA']:
        signal = "Filter: Bearish (Looking for Short Breakout)"
        if position == -1: signal = "Currently SHORT"

    signal_df = pd.DataFrame({
        "Metric": ["Date", "Close Price", "50-Day DMA", "100-Day DMA", "20-Day ATR", "Current Status"],
        "Value": [
            last_row.name.strftime('%Y-%m-%d'),
            f"{last_row['Close']:.2f}",
            f"{last_row['50_DMA']:.2f}",
            f"{last_row['100_DMA']:.2f}",
            f"{last_row['ATR']:.2f}",
            signal
        ]
    })
    st.table(signal_df)