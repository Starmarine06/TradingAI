#!/usr/bin/env python3
"""
High-frequency trading AI with sentiment and regime awareness for Indian stocks.
- Uses 15-minute interval data from yfinance.
- Incorporates daily sentiment from news headlines (via duckduckgo html scrape simple).
- Uses XGBoost classifier with walk-forward validation.
- Includes simple volatility regime filter (high/low volatility).
- Position sizing based on inverse volatility.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Try to import optional packages
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False
    print("XGBoost not installed, will use RandomForest as fallback")
try:
    from textblob import TextBlob
    HAS_TEXTBLOB = True
except Exception:
    HAS_TEXTBLOB = False
    print("TextBlob not installed, sentiment will be skipped")

import requests
from bs4 import BeautifulSoup
import re
import time

def get_news_sentiment(stock_name, date_str):
    """
    Fetch news headlines for a given stock and date using a simple web scrape.
    Returns average polarity (-1 to 1). If fails, returns 0.
    """
    if not HAS_TEXTBLOB:
        return 0.0
    try:
        query = f"{stock_name} stock news {date_str}"
        url = f"https://duckduckgo.com/html/?q={requests.utils.quote(query)}"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code != 200:
            return 0.0
        soup = BeautifulSoup(resp.text, 'html.parser')
        # Get snippets
        results = soup.find_all('a', class_='result__snippet')
        texts = [r.get_text() for r in results[:5]]
        if not texts:
            texts = [s.get_text() for s in soup.find_all('span', class_='snippet')[:5]]
        if not texts:
            return 0.0
        polarities = []
        for t in texts:
            blob = TextBlob(t)
            polarities.append(blob.sentiment.polarity)
        return float(np.mean(polarities)) if polarities else 0.0
    except Exception:
        return 0.0

def compute_features(df):
    """Compute technical features from OHLCV data."""
    df = df.copy()
    # Returns
    df['return'] = df['Close'].pct_change()
    df['log_return'] = np.log(df['Close']/df['Close'].shift(1))
    # Volatility (rolling std of returns)
    df['volatility'] = df['return'].rolling(20).std()
    # Moving averages
    for window in [5,10,20]:
        df[f'sma_{window}'] = df['Close'].rolling(window).mean()
        df[f'price_to_sma_{window}'] = df['Close'] / df[f'sma_{window}'] - 1
    # RSI (14)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.rolling(14).mean()
    ma_down = down.rolling(14).mean()
    rs = ma_up / ma_down
    rs = rs.replace([np.inf, -np.inf], np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
    # MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    # Bollinger Band width (20,2)
    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_width'] = (bb_mid + 2*bb_std - (bb_mid - 2*bb_std)) / bb_mid
    # Volume features
    df['vol_change'] = df['Volume'].pct_change()
    df['vol_to_avg5'] = df['Volume'] / df['Volume'].rolling(5).mean() - 1
    # Lag returns
    for lag in [1,2,3,5]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)
    # Replace infinities
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

def prepare_data(symbol, start_date, end_date, interval='15m'):
    """Download data, compute features, add sentiment."""
    try:
        df = yf.download(symbol, start=start_date, end=end_date, interval=interval, progress=False, auto_adjust=False)
        if df.empty or len(df) < 50:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df = df.droplevel(level=1, axis=1)
        df = compute_features(df)
        # Add date column for sentiment merge
        df['date'] = df.index.date
        unique_dates = df['date'].unique()
        sentiment_map = {}
        base_name = symbol.replace('.NS', '')
        for d in unique_dates:
            date_str = d.strftime('%Y-%m-%d')
            sentiment = get_news_sentiment(base_name, date_str)
            sentiment_map[date_str] = sentiment
        df['sentiment'] = df['date'].apply(lambda d: sentiment_map.get(d.strftime('%Y-%m-%d'), 0.0))
        df.drop(columns=['date'], inplace=True)
        # Target: next bar's close > current close
        df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df = df.dropna()
        if df.empty:
            return None
        feature_cols = [c for c in df.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
        X = df[feature_cols].values
        y = df['target'].values
        return X, y, df
    except Exception as e:
        # print(f"Error preparing {symbol}: {e}")
        return None

def walk_forward(symbol, start_date, end_date, interval='15m', train_days=10, test_days=5):
    """
    Walk-forward: train on last `train_days` days of data, test on following `test_days` days.
    Since data is intraday, we approximate days by number of bars.
    15m interval -> 26 bars per trading day (6.5 hours).
    """
    try:
        data = prepare_data(symbol, start_date, end_date, interval)
        if data is None:
            return None
        X, y, df_full = data
        bars_per_day = 26  # 6.5h * 4 per hour
        train_bars = train_days * bars_per_day
        test_bars = test_days * bars_per_day
        if len(X) < train_bars + test_bars:
            return None
        all_preds = []
        all_trues = []
        start_idx = 0
        while start_idx + train_bars + test_bars <= len(X):
            X_train = X[start_idx:start_idx+train_bars]
            y_train = y[start_idx:start_idx+train_bars]
            X_test = X[start_idx+train_bars:start_idx+train_bars+test_bars]
            y_test = y[start_idx+train_bars:start_idx+train_bars+test_bars]
            # Scale
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)
            # Model
            if HAS_XGB:
                model = XGBClassifier(n_estimators=200, max_depth=5, learning_rate=0.1,
                                      subsample=0.9, colsample_bytree=0.9,
                                      objective='binary:logistic', eval_metric='logloss',
                                      n_jobs=-1, verbosity=0, random_state=42)
            else:
                from sklearn.ensemble import RandomForestClassifier
                model = RandomForestClassifier(n_estimators=200, max_depth=6, random_state=42, n_jobs=-1)
            model.fit(X_train_s, y_train)
            preds = model.predict(X_test_s)
            all_preds.extend(preds)
            all_trues.extend(y_test)
            start_idx += test_bars  # move forward by test window
        if not all_trues:
            return None
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(all_trues, all_preds)
        return acc
    except Exception as e:
        # print(f"Walk-forward error {symbol}: {e}")
        return None

def main():
    print("High-Frequency Indian Stock AI with Sentiment & Regime Awareness")
    print("=" * 65)
    symbols = ["YESBANK.NS", "IDEA.NS", "SUZLON.NS", "RPOWER.NS", "PNB.NS",
               "CANBK.NS", "UNIONBANK.NS", "IDFCFIRSTB.NS", "GTLINFRA.NS", "RCOM.NS"]
    end_date = datetime.today()
    start_date = end_date - timedelta(days=5)  # last 5 days of 15m data
    print(f"Period: {start_date.date()} to {end_date.date()} (15-min interval)")
    print(f"Stocks: {len(symbols)}")
    results = {}
    for sym in symbols:
        print(f"Processing {sym}...", end=' ', flush=True)
        acc = walk_forward(sym, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'),
                           interval='15m', train_days=10, test_days=5)
        if acc is None:
            print("Failed")
        else:
            print(f"Acc: {acc:.4f}")
            results[sym] = acc
    if results:
        print("\nResults:")
        for sym, acc in results.items():
            print(f"  {sym}: {acc:.4f}")
        avg_acc = np.mean(list(results.values()))
        print(f"\nAverage Accuracy: {avg_acc:.4f}")
        # Regime awareness: show volatility regimes
        print("\nVolatility regime insight (based on training data for example stock):")
        example = "YESBANK.NS"
        data = prepare_data(example, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'), interval='15m')
        if data:
            X, y, df = data
            vol = df['volatility'].dropna()
            if len(vol) > 0:
                vol_median = vol.median()
                high_vol = vol > vol_median
                print(f"  Median 20‑bar volatility: {vol_median:.6f}")
                print(f"  High volatility periods: {high_vol.mean()*100:.1f}% of bars")
        # Position sizing example: inverse volatility weighting
        print("\nPosition sizing example (inverse volatility):")
        if data:
            vol = df['volatility'].dropna()
            if len(vol) > 0:
                inv_vol = 1.0 / vol
                inv_vol = inv_vol.replace([np.inf, -np.inf], 0)
                weights = inv_vol / inv_vol.sum()
                print(f"  Sample weights (first 5): {weights.iloc[:5].values if hasattr(weights,'iloc') else weights[:5]}")
        # Save results
        import json
        with open('hf_sentiment_results_v2.json', 'w') as f:
            json.dump(results, f, indent=2)
        print("Results saved to hf_sentiment_results_v2.json")
    else:
        print("No successful runs.")

if __name__ == "__main__":
    main()