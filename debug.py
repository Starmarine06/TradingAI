print("Script started")
import yfinance as yf
from datetime import datetime, timedelta
print("Imported yf and datetime")
symbol = "YESBANK.NS"
end_date = datetime.today()
start_date = end_date - timedelta(days=5)
print(f"Dates: {start_date} to {end_date}")
df = yf.download(symbol, start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
print(f"Downloaded shape: {df.shape}")