import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

symbol = "YESBANK.NS"
days = 250
end = datetime.today()
start = end - timedelta(days=days+10)  # extra for indicators
print(f"Downloading from {start} to {end}")
df = yf.download(symbol, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
print(f"Downloaded df shape: {df.shape}")
print(f"Downloaded df columns: {df.columns.tolist()}")
print(f"Downloaded df columns type: {type(df.columns)}")
# Flatten multi-index columns (e.g., ('Close', 'YESBANK.NS') -> 'Close')
df.columns = df.columns.get_level_values(0)
print(f"After flattening, df columns: {df.columns.tolist()}")
print(f"After flattening, df columns type: {type(df.columns)}")
if df.empty or len(df) < 50:
    print("DataFrame empty or too small")
else:
    print("Proceeding to compute features...")
    # We'll skip compute_features for now and just test the target creation
    # But we need at least Close column
    if 'Close' not in df.columns:
        print("ERROR: 'Close' column not found!")
        print(f"Available columns: {df.columns.tolist()}")
    else:
        print("'Close' column found.")
        # Try to create target
        print("Creating target...")
        target_series = (df['Close'].shift(-1) > df['Close']).astype(int)
        print(f"Target series shape: {target_series.shape}")
        print(f"Target series dtype: {target_series.dtype}")
        print(f"Target series name: {target_series.name}")
        df['target'] = target_series
        print(f"After assignment, df columns: {df.columns.tolist()}")
        print(f"'target' in df.columns: {'target' in df.columns}")
        # Now try dropna
        print("About to dropna...")
        try:
            train_df = df.dropna(subset=['target']).copy()
            print(f"Success! Train df shape: {train_df.shape}")
        except Exception as e:
            print(f"Error in dropna: {e}")
            print(f"df.head(): {df.head()}")
            print(f"df.dtypes: {df.dtypes}")