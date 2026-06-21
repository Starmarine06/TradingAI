#!/usr/bin/env python3
import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Download a small amount of data
end = datetime.today()
start = end - timedelta(days=50)  # About 1.5 months

print(f"Downloading data from {start.date()} to {end.date()}...")
df_raw = yf.download('RELIANCE.NS', start=start.strftime('%Y-%m-%d'),
                     end=end.strftime('%Y-%m-%d'), progress=False)

print(f"Downloaded {len(df_raw)} rows")

# Flatten MultiIndex columns if present (same as in original code)
if isinstance(df_raw.columns, pd.MultiIndex):
    df_raw.columns = df_raw.columns.get_level_values(0)

print(f"After flattening - Columns: {list(df_raw.columns)}")

# Now test computing indicators
print("\nComputing indicators...")
try:
    # Import the indicator function from the original engine
    import sys
    sys.path.append('.')
    from indian_trading_engine import compute_all_indicators

    df_with_indicators = compute_all_indicators(df_raw.copy())
    print(f"Successfully computed indicators. Shape: {df_with_indicators.shape}")
    print(f"Number of indicator columns: {len(df_with_indicators.columns)}")

    # Show some indicator values
    print("\nSample indicator values (last row):")
    last_row = df_with_indicators.iloc[-1]
    indicator_cols = [col for col in df_with_indicators.columns
                     if col not in ['Open', 'High', 'Low', 'Close', 'Volume']]
    print(f"Total indicator columns: {len(indicator_cols)}")

    # Show first 10 indicators
    for col in indicator_cols[:10]:
        if col in last_row and not pd.isna(last_row[col]):
            print(f"  {col}: {last_row[col]:.4f}")
        elif col in last_row:
            print(f"  {col}: NaN")

    # Check for any NaN values in the last few rows
    print(f"\nChecking for NaN values in last 5 rows:")
    for col in indicator_cols[:5]:
        nan_count = df_with_indicators[col].isna().sum()
        print(f"  {col}: {nan_count} NaN values")

except Exception as e:
    print(f"Error computing indicators: {e}")
    import traceback
    traceback.print_exc()