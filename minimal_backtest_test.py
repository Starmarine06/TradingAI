#!/usr/bin/env python3
import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Test the indicator computation
print("Testing indicator computation...")

# Download a small amount of data
end = datetime.today()
start = end - timedelta(days=100)  # About 3 months

print(f"Downloading data from {start.date()} to {end.date()}...")
df_raw = yf.download('RELIANCE.NS', start=start.strftime('%Y-%m-%d'),
                     end=end.strftime('%Y-%m-%d'), progress=False)

print(f"Downloaded {len(df_raw)} rows")
if len(df_raw) > 0:
    print("First few rows:")
    print(df_raw.head())

    # Test computing indicators
    print("\nComputing indicators...")
    try:
        # Import the indicator function from the original engine
        import sys
        sys.path.append('.')
        from indian_trading_engine import compute_all_indicators

        df_with_indicators = compute_all_indicators(df_raw.copy())
        print(f"Successfully computed indicators. Shape: {df_with_indicators.shape}")
        print(f"Columns: {list(df_with_indicators.columns)}")

        # Show some indicator values
        print("\nSample indicator values (last row):")
        last_row = df_with_indicators.iloc[-1]
        for col in ['rsi_14', 'macd_hist', 'adx_14', 'bb_pct_20']:
            if col in last_row:
                print(f"  {col}: {last_row[col]}")

    except Exception as e:
        print(f"Error computing indicators: {e}")
        import traceback
        traceback.print_exc()
else:
    print("No data downloaded!")