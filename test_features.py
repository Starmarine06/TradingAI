import yfinance as yf
import pandas as pd
import numpy as np
sym = "YESBANK.NS"
df = yf.download(sym, start="2025-12-19", end="2026-06-17", progress=False, auto_adjust=False)
print("Raw shape:", df.shape)
print("Columns:", df.columns)
# compute features manually
df['return'] = df['Close'].pct_change()
print("After return, NaNs:", df['return'].isna().sum())
df['sma_5'] = df['Close'].rolling(5).mean()
print("After sma5, NaNs:", df['sma_5'].isna().sum())
df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
print("After target, NaNs:", df['target'].isna().sum())
df2 = df.dropna()
print("After dropna shape:", df2.shape)
if df2.shape[0] > 0:
    print("Success")
else:
    print("All rows dropped")