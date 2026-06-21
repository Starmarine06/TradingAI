import warnings
warnings.filterwarnings('ignore')

import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

# Test downloading a small amount of data
print("Downloading 1 month of data for RELIANCE.NS...")
end = datetime.today()
start = end - timedelta(days=30)

df = yf.download('RELIANCE.NS', start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False)
print(f"Downloaded {len(df)} rows")
print(df.head() if len(df) > 0 else "No data")