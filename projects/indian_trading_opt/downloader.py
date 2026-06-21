"""
projects/indian_trading_opt/downloader.py
Author: Downloader Implementer
Description: Stock Data Downloader for Indian trading optimizer framework.
"""
import yfinance as yf
import pandas as pd
from typing import List

def download_stock_data(tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """
    Downloads historical daily stock data for the given tickers and date range.
    
    Parameters:
    -----------
    tickers : List[str]
        A list of ticker symbols (strings) to download, e.g. ["RELIANCE.NS"].
    start_date : str
        The start date of the historical range in YYYY-MM-DD format.
    end_date : str
        The end date of the historical range in YYYY-MM-DD format.
        
    Returns:
    --------
    pd.DataFrame
        A cleaned DataFrame containing:
        - Date (Datetime)
        - Ticker (String)
        - Open, High, Low, Close, Volume (Floats)
        
    Raises:
    -------
    ValueError:
        If tickers list is empty, symbols are invalid, date format is incorrect,
        start_date is after end_date, or downloading fails for any ticker.
    """
    # 1. Validate inputs
    if not isinstance(tickers, list):
        raise ValueError("Tickers must be a list of strings.")
    if len(tickers) == 0:
        raise ValueError("Tickers list cannot be empty.")
    
    for ticker in tickers:
        if not isinstance(ticker, str) or not ticker.strip():
            raise ValueError("All tickers must be non-empty strings.")
            
    # Capitalize, strip, and deduplicate tickers list at the start
    tickers = list(dict.fromkeys([t.upper().strip() for t in tickers]))
            
    try:
        start_dt = pd.to_datetime(start_date, format="%Y-%m-%d")
        end_dt = pd.to_datetime(end_date, format="%Y-%m-%d")
    except Exception as e:
        raise ValueError(f"Invalid date format. Use YYYY-MM-DD. Error: {e}")
        
    if start_dt > end_dt:
        raise ValueError(f"start_date ({start_date}) cannot be after end_date ({end_date}).")
        
    # 2. Download data via yfinance
    try:
        df = yf.download(tickers, start=start_date, end=end_date, progress=False, auto_adjust=True)
    except Exception as e:
        raise ValueError(f"yfinance download failed: {e}")
        
    if df.empty:
        raise ValueError(f"No data returned from yfinance for tickers {tickers} between {start_date} and {end_date}.")

    # 3. Handle MultiIndex vs Single Index columns
    if not isinstance(df.columns, pd.MultiIndex):
        if len(tickers) == 1:
            ticker = tickers[0]
            df.columns = pd.MultiIndex.from_tuples([(col, ticker) for col in df.columns])
        else:
            raise ValueError("Failed to download data for multiple tickers. Some tickers may be invalid or delisted.")
    else:
        # Convert Level 1 (tickers) to uppercase to handle case insensitivity
        df.columns = pd.MultiIndex.from_tuples(
            [(col[0], str(col[1]).upper()) for col in df.columns]
        )
            
    # 4. Verify each ticker's data completeness
    level1_cols = df.columns.get_level_values(1)
    for ticker in tickers:
        if ticker not in level1_cols:
            raise ValueError(f"Ticker '{ticker}' not found in downloaded data columns. Ticker may be invalid.")
            
        # Check if all Close prices for this ticker are NaN
        ticker_df = df.xs(ticker, level=1, axis=1)
        if 'Close' not in ticker_df.columns:
            raise ValueError(f"No 'Close' price found for ticker '{ticker}'. Ticker may be invalid.")
        close_series = ticker_df['Close']
        if close_series.dropna().empty:
            raise ValueError(f"No valid trading data found for ticker '{ticker}'. Ticker may be invalid or delisted.")

    # 5. Reshape DataFrame using stack
    try:
        stacked = df.stack(level=1, future_stack=True)
    except TypeError:
        # Fallback for older pandas versions
        stacked = df.stack(level=1)
        
    stacked = stacked.reset_index()
    
    # 6. Standardize column names
    rename_dict = {}
    for col in stacked.columns:
        if str(col).lower() in ['level_1', 'ticker']:
            rename_dict[col] = 'Ticker'
        elif str(col).lower() in ['date', 'datetime', 'index', 'level_0']:
            rename_dict[col] = 'Date'
            
    stacked = stacked.rename(columns=rename_dict)
    
    # 7. Final filtering and cleaning
    required_cols = ['Date', 'Ticker', 'Open', 'High', 'Low', 'Close', 'Volume']
    missing_cols = [c for c in required_cols if c not in stacked.columns]
    if missing_cols:
        raise ValueError(f"Parsed DataFrame is missing required columns: {missing_cols}")
        
    stacked = stacked[required_cols]
    
    # Drop rows where critical fields are NaN (like weekends or holidays)
    stacked = stacked.dropna(subset=['Open', 'High', 'Low', 'Close', 'Volume'])
    
    # Verify that every ticker in the input list has at least one valid row remaining after cleaning
    for ticker in tickers:
        ticker_data = stacked[stacked['Ticker'] == ticker]
        if ticker_data.empty:
            raise ValueError(f"No valid trading data found for ticker '{ticker}'. Ticker may be invalid or delisted.")
    
    # Format Date column to timezone-naive datetime and sort chronologically
    try:
        stacked['Date'] = pd.to_datetime(stacked['Date']).dt.tz_localize(None)
    except Exception:
        stacked['Date'] = pd.to_datetime(stacked['Date'])
    stacked = stacked.sort_values(by=['Ticker', 'Date']).reset_index(drop=True)
    
    return stacked
