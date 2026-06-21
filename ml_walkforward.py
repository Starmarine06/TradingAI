#!/usr/bin/env python3
"""
Walk-forward backtest using Random Forest on Indian stocks
"""
import yfinance as yf
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

def compute_features(df):
    df = df.copy()
    # Basic returns
    df['return'] = df['Close'].pct_change()
    df['log_return'] = np.log(df['Close']/df['Close'].shift(1))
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
    rsi = 100 - (100 / (1 + ma_up/ma_down))
    df['rsi'] = rsi
    # MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    # Bollinger Bands width (20,2)
    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_width'] = (bb_mid + 2*bb_std - (bb_mid - 2*bb_std)) / bb_mid
    # Volatility (5-day std of returns)
    df['volatility'] = df['return'].rolling(5).std()
    # Volume features
    df['vol_change'] = df['Volume'].pct_change()
    df['vol_to_avg5'] = df['Volume'] / df['Volume'].rolling(5).mean() - 1
    # Lagged returns (1,2,3 days)
    for lag in [1,2,3]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)
    return df

def prepare_data(symbol, start_date, end_date):
    try:
        df = yf.download(symbol, start=start_date, end=end_date, progress=False)
        if df.empty or len(df) < 50:
            return None, None
        df = compute_features(df)
        # Target: next day's close > today's close
        df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df = df.dropna()
        if df.empty:
            return None, None
        # Feature columns (exclude target and non-predictive)
        feature_cols = [c for c in df.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
        X = df[feature_cols].values
        y = df['target'].values
        return X, y
    except Exception as e:
        return None, None

def walk_forward(symbol, start_date, end_date, train_days=60, test_days=20):
    try:
        df = yf.download(symbol, start=start_date, end=end_date, progress=False)
        if df.empty or len(df) < train_days + test_days:
            return None
        df = compute_features(df)
        df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df = df.dropna()
        if len(df) < train_days + test_days:
            return None
        # We'll do a rolling walk-forward: start at 0, train on [0:train], test on [train:train+test]
        # then slide by test_days
        all_preds = []
        all_trues = []
        start_idx = 0
        while start_idx + train_days + test_days <= len(df):
            train_slice = df.iloc[start_idx:start_idx+train_days]
            test_slice = df.iloc[start_idx+train_days:start_idx+train_days+test_days]
            # Features
            feature_cols = [c for c in train_slice.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
            X_train = train_slice[feature_cols].values
            y_train = train_slice['target'].values
            X_test = test_slice[feature_cols].values
            y_test = test_slice['target'].values
            # Scale
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)
            # Model
            clf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
            clf.fit(X_train_s, y_train)
            preds = clf.predict(X_test_s)
            all_preds.extend(preds)
            all_trues.extend(y_test)
            start_idx += test_days
        if not all_trues:
            return None
        acc = accuracy_score(all_trues, all_preds)
        return acc
    except Exception as e:
        return None

def main():
    print("Indian Stock Trading AI - ML Walk-forward")
    print("=" * 50)
    symbols = ["YESBANK.NS", "IDEA.NS", "SUZLON.NS", "RPOWER.NS", "PNB.NS"]
    end_date = pd.Timestamp.today()
    start_date = end_date - pd.Timedelta(days=180)  # approx 6 months
    print(f"Period: {start_date.date()} to {end_date.date()}")
    results = {}
    for sym in symbols:
        print(f"Processing {sym}...", end=' ')
        acc = walk_forward(sym, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'), train_days=60, test_days=20)
        if acc is None:
            print("Failed")
        else:
            print(f"Accuracy: {acc:.4f}")
            results[sym] = acc
    if results:
        print("\nResults:")
        for sym, acc in results.items():
            print(f"  {sym}: {acc:.4f}")
        avg_acc = np.mean(list(results.values()))
        print(f"\nAverage Accuracy: {avg_acc:.4f}")
    else:
        print("No successful results.")

if __name__ == "__main__":
    main()