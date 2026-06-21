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
    rs = ma_up / ma_down
    rs = rs.replace([np.inf, -np.inf], np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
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
    # Replace infinities with NaN
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

def walk_forward(symbol, start_date, end_date, train_days=60, test_days=20):
    try:
        df = yf.download(symbol, start=start_date, end=end_date, progress=False, auto_adjust=False)
        if df.empty or len(df) < 50:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df = df.droplevel(level=1, axis=1)
        df = compute_features(df)
        df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df = df.dropna()
        if len(df) < train_days + test_days:
            return None
        all_preds = []
        all_trues = []
        start_idx = 0
        while start_idx + train_days + test_days <= len(df):
            train_slice = df.iloc[start_idx:start_idx+train_days]
            test_slice = df.iloc[start_idx+train_days:start_idx+train_days+test_days]
            feature_cols = [c for c in train_slice.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
            X_train = train_slice[feature_cols].values
            y_train = train_slice['target'].values
            X_test = test_slice[feature_cols].values
            y_test = test_slice['target'].values
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)
            clf = RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42, n_jobs=-1)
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
        # print(f"Error {symbol}: {e}")
        return None

def main():
    print("Indian Stock Trading AI - ML Walk-forward (final v2)")
    print("=" * 50)
    symbols = ["YESBANK.NS", "IDEA.NS", "SUZLON.NS", "RPOWER.NS", "PNB.NS",
               "CANBK.NS", "UNIONBANK.NS", "IDFCFIRSTB.NS", "GTLINFRA.NS", "RCOM.NS"]
    end_date = pd.Timestamp.today()
    start_date = end_date - pd.Timedelta(days=180)  # approx 6 months
    print(f"Period: {start_date.date()} to {end_date.date()}")
    print(f"Stocks: {len(symbols)}")
    results = {}
    for sym in symbols:
        print(f"Processing {sym}...", end=' ', flush=True)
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
        # Save results
        import json
        with open('ml_walkforward_results_v2.json', 'w') as f:
            json.dump(results, f, indent=2)
        print("Results saved to ml_walkforward_results_v2.json")
    else:
        print("No successful results.")

if __name__ == "__main__":
    main()