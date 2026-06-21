import sys
import pandas as pd
import numpy as np
from unittest.mock import MagicMock

# 1. Mock winsound if on non-Windows platforms
class MockWinsound:
    def __init__(self):
        self.beeps = []
        
    def Beep(self, frequency: int, duration: int) -> None:
        self.beeps.append((frequency, duration))
        
    def reset(self) -> None:
        self.beeps = []

# Instantiate global mock winsound
mock_winsound_instance = MockWinsound()

if sys.platform != "win32":
    sys.modules["winsound"] = mock_winsound_instance

# 2. Deterministic stock data generator (at least 3-5 years / 750+ rows)
def generate_deterministic_data(ticker: str, start_date: str = "2020-01-01", end_date: str = "2024-12-31") -> pd.DataFrame:
    """
    Generates deterministic historical stock data for testing.
    Ensures at least 750+ business days.
    """
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date)
    dates = pd.date_range(start=start, end=end, freq='B') # Business days only
    
    # We use a deterministic seed based on ticker name
    seed = sum(ord(c) for c in ticker)
    np.random.seed(seed)
    
    n_days = len(dates)
    if n_days < 750:
        # If dates range is too small, warn or force 750 days
        pass

    # Random walk with slight upward drift
    drift = 0.0003
    volatility = 0.015
    returns = np.random.normal(drift, volatility, n_days)
    
    # Price path
    prices = 100.0 * np.exp(np.cumsum(returns))
    
    # High, Low, Open, Close, Volume
    close = prices
    open_p = close * (1.0 + np.random.normal(0, 0.004, n_days))
    high = np.maximum(open_p, close) * (1.0 + np.abs(np.random.normal(0, 0.005, n_days)))
    low = np.minimum(open_p, close) * (1.0 - np.abs(np.random.normal(0, 0.005, n_days)))
    volume = np.random.randint(100000, 5000000, size=n_days)
    
    df = pd.DataFrame({
        'Open': open_p,
        'High': high,
        'Low': low,
        'Close': close,
        'Volume': volume.astype(float)
    }, index=dates)
    df.index.name = 'Date'
    return df

# Mock yfinance.download
def mock_yf_download(tickers, start=None, end=None, *args, **kwargs):
    if isinstance(tickers, str):
        ticker_list = [tickers]
    else:
        ticker_list = list(tickers)
        
    start_str = start if start else "2020-01-01"
    end_str = end if end else "2024-12-31"
    
    if len(ticker_list) == 1:
        # Returns a dataframe with single index columns
        return generate_deterministic_data(ticker_list[0], start_str, end_str)
    else:
        # Returns MultiIndex columns
        dfs = {t: generate_deterministic_data(t, start_str, end_str) for t in ticker_list}
        index = dfs[ticker_list[0]].index
        
        # Build MultiIndex
        columns = pd.MultiIndex.from_product(
            [['Open', 'High', 'Low', 'Close', 'Volume'], ticker_list],
            names=['Price', 'Ticker']
        )
        
        # Create consolidated DataFrame
        data = {}
        for metric in ['Open', 'High', 'Low', 'Close', 'Volume']:
            for t in ticker_list:
                data[(metric, t)] = dfs[t][metric]
                
        df_multi = pd.DataFrame(data, index=index)
        # Ensure column order matches standard MultiIndex
        df_multi = df_multi.reindex(columns=columns)
        return df_multi

# Mock yfinance.Ticker
class MockTicker:
    def __init__(self, ticker):
        self.ticker = ticker
        
    def history(self, period="max", start=None, end=None, interval="1d", *args, **kwargs):
        start_str = start if start else "2020-01-01"
        end_str = end if end else "2024-12-31"
        return generate_deterministic_data(self.ticker, start_str, end_str)

# 3. Deterministic stream for real-time dashboard loops
def get_deterministic_realtime_stream(ticker: str, start_price: float = 100.0, steps: int = 50) -> list:
    """
    Returns a list of price ticks representing real-time updates.
    """
    seed = sum(ord(c) for c in ticker) + 42
    np.random.seed(seed)
    prices = [start_price]
    for _ in range(steps - 1):
        # Micro price fluctuations
        change = np.random.normal(0, 0.002)
        prices.append(round(prices[-1] * (1.0 + change), 2))
    return prices
