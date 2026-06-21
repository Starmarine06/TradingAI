import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def compute_features(df):
    df = df.copy()
    # Returns
    df['return'] = df['Close'].pct_change()
    # RSI (14)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.rolling(14).mean()
    ma_down = down.rolling(14).mean()
    rs = ma_up / ma_down
    rs = rs.replace([np.inf, -np.inf], np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
    # MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    # Bollinger Band width (20,2)
    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_width'] = (bb_mid + 2*bb_std - (bb_mid - 2*bb_std)) / bb_mid
    # Volatility (5‑day std of returns)
    df['volatility'] = df['return'].rolling(5).std()
    # Volume change
    df['vol_change'] = df['Volume'].pct_change()
    # Lag returns
    for lag in [1,2,3]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

symbol = "YESBANK.NS"
days = 250
end = datetime.today()
start = end - timedelta(days=days+10)  # extra for indicators
print(f"Downloading from {start} to {end}")
df = yf.download(symbol, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
print(f"Downloaded df shape: {df.shape}")
print(f"Downloaded df columns: {df.columns.tolist()}")
# Flatten multi-index columns (e.g., ('Close', 'YESBANK.NS') -> 'Close')
df.columns = df.columns.get_level_values(0)
print(f"After flattening, df columns: {df.columns.tolist()}")
if df.empty or len(df) < 50:
    print("DataFrame empty or too small")
else:
    print("Proceeding to compute features...")
    df = compute_features(df)
    print(f"After compute_features, df shape: {df.shape}")
    print(f"After compute_features, df columns: {df.columns.tolist()}")
    # Add date column for sentiment merge
    df['date'] = df.index.date
    unique_dates = df['date'].unique()
    sentiment_map = {}
    # Extract a readable name from symbol (remove .NS)
    base_name = symbol.replace('.NS', '')
    print(f"Processing {len(unique_dates)} unique dates for sentiment...")
    for d in unique_dates:
        date_str = d.strftime('%Y-%m-%d')
        sentiment = 0.0  # Simplify
        sentiment_map[date_str] = sentiment
    df['sentiment'] = df['date'].apply(lambda d: sentiment_map.get(d.strftime('%Y-%m-%d'), 0.0))
    df.drop(columns=['date'], inplace=True)
    print(f"After sentiment, df shape: {df.shape}")
    print(f"After sentiment, df columns: {df.columns.tolist()}")
    # Target: next day's close > today's close
    print("Creating target...")
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    print(f"After target assignment, df shape: {df.shape}")
    print(f"After target assignment, df columns: {df.columns.tolist()}")
    print(f"'target' in df.columns: {'target' in df.columns}")
    # Create training dataset where target is not NaN
    print("About to dropna...")
    try:
        train_df = df.dropna(subset=['target']).copy()
        print(f"Success! Train df shape: {train_df.shape}")
    except Exception as e:
        print(f"Error in dropna: {e}")
        print(f"df.head(): {df.head()}")
        print(f"df.dtypes: {df.dtypes}")