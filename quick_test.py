import yfinance as yf
import pandas as pd
from datetime import datetime, timedelta

symbol = "YESBANK.NS"
end = datetime.today()
start = end - timedelta(days=50)
print(f"Downloading {symbol} from {start} to {end}")
df = yf.download(symbol, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
print(f"Downloaded shape: {df.shape}")
if df.empty:
    print("Empty!")
else:
    print(df.head())
    print("Columns:", df.columns.tolist())