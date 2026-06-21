import yfinance as yf
import pandas as pd
import numpy as np
sym = "YESBANK.NS"
df = yf.download(sym, start="2025-12-19", end="2026-06-17", progress=False, auto_adjust=False)
if isinstance(df.columns, pd.MultiIndex):
    df = df.droplevel(level=1, axis=1)
print("Raw shape:", df.shape)
# compute features stepwise
df['return'] = df['Close'].pct_change()
print("After return:", df.shape)
df['log_return'] = np.log(df['Close']/df['Close'].shift(1))
print("After log_return:", df.shape)
for w in [5,10,20]:
    df[f'sma_{w}'] = df['Close'].rolling(w).mean()
    df[f'price_to_sma_{w}'] = df['Close'] / df[f'sma_{w}'] - 1
print("After SMAs:", df.shape)
delta = df['Close'].diff()
up = delta.clip(lower=0)
down = -delta.clip(upper=0)
ma_up = up.rolling(14).mean()
ma_down = down.rolling(14).mean()
rs = ma_up / ma_down
rs = rs.replace([np.inf, -np.inf], np.nan)
df['rsi'] = 100 - (100 / (1 + rs))
print("After RSI:", df.shape)
ema12 = df['Close'].ewm(span=12, adjust=False).mean()
ema26 = df['Close'].ewm(span=26, adjust=False).mean()
df['macd'] = ema12 - ema26
df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
df['macd_hist'] = df['macd'] - df['macd_signal']
print("After MACD:", df.shape)
bb_mid = df['Close'].rolling(20).mean()
bb_std = df['Close'].rolling(20).std()
df['bb_width'] = (bb_mid + 2*bb_std - (bb_mid - 2*bb_std)) / bb_mid
print("After BB width:", df.shape)
df['volatility'] = df['return'].rolling(5).std()
print("After volatility:", df.shape)
df['vol_change'] = df['Volume'].pct_change()
df['vol_to_avg5'] = df['Volume'] / df['Volume'].rolling(5).mean() - 1
print("After volume features:", df.shape)
for lag in [1,2,3]:
    df[f'return_lag{lag}'] = df['return'].shift(lag)
print("After lagged returns:", df.shape)
print("Total NaNs per column:")
print(df.isna().sum())
df_clean = df.dropna()
print("After dropna shape:", df_clean.shape)
if df_clean.shape[0] > 0:
    print("Success, rows:", df_clean.shape[0])
else:
    print("All rows NaN")