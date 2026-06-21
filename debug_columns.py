#!/usr/bin/env python3
import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Download a small amount of data
end = datetime.today()
start = end - timedelta(days=10)  # Just 10 days for quick test

print(f"Downloading data from {start.date()} to {end.date()}...")
df_raw = yf.download('RELIANCE.NS', start=start.strftime('%Y-%m-%d'),
                     end=end.strftime('%Y-%m-%d'), progress=False)

print(f"Downloaded {len(df_raw)} rows")
print(f"Columns type: {type(df_raw.columns)}")
print(f"Columns: {df_raw.columns}")
print(f"Column values: {df_raw.columns.values}")

if hasattr(df_raw.columns, 'levels'):
    print(f"Number of levels: {df_raw.columns.nlevels}")
    if df_raw.columns.nlevels > 1:
        print(f"Level 0: {df_raw.columns.levels[0]}")
        print(f"Level 1: {df_raw.columns.levels[1]}")

# Try flattening
if isinstance(df_raw.columns, pd.MultiIndex):
    print("Flattening MultiIndex columns...")
    df_raw.columns = df_raw.columns.get_level_values(0)
    print(f"After flattening - Columns: {df_raw.columns}")

print("\nFirst few rows:")
print(df_raw.head())

# Check data types of columns
print(f"\nColumn dtypes:")
for col in df_raw.columns:
    print(f"  {col}: {df_raw[col].dtype}")