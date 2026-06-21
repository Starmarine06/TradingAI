#!/usr/bin/env python3
"""
Hourly frequency trading AI for Indian stocks.
- Uses 60-minute interval data from yfinance.
- XGBoost/RandomForest classifier with walk-forward validation.
- Volatility regime detection (high/low volatility based on rolling std).
- Position sizing based on inverse volatility.
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False
    print("XGBoost not installed, will use RandomForest as fallback")

def compute_features(df):
    df = df.copy()
    df['return'] = df['Close'].pct_change()
    df['log_return'] = np.log(df['Close']/df['Close'].shift(1))
    for window in [5,10,20]:
        df[f'sma_{window}'] = df['Close'].rolling(window).mean()
        df[f'price_to_sma_{window}'] = df['Close'] / df[f'sma_{window}'] - 1
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.rolling(14).mean()
    ma_down = down.rolling(14).mean()
    rs = ma_up / ma_down
    rs = rs.replace([np.inf, -np.inf], np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_width'] = (bb_mid + 2*bb_std - (bb_mid - 2*bb_std)) / bb_mid
    df['volatility'] = df['return'].rolling(20).std()
    df['vol_change'] = df['Volume'].pct_change()
    df['vol_to_avg5'] = df['Volume'] / df['Volume'].rolling(5).mean() - 1
    for lag in [1,2,3,5]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

def prepare_data(symbol, start_date, end_date, interval='60m'):
    try:
        df = yf.download(symbol, start=start_date, end=end_date, interval=interval, progress=False, auto_adjust=False)
        if df.empty or len(df) < 30:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df = df.droplevel(level=1, axis=1)
        df = compute_features(df)
        df['sentiment'] = 0.0  # placeholder for future sentiment
        df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df = df.dropna()
        if df.empty:
            return None
        feature_cols = [c for c in df.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
        X = df[feature_cols].values
        y = df['target'].values
        return X, y, df
    except Exception as e:
        return None

def walk_forward(symbol, start_date, end_date, interval='60m', train_days=10, test_days=5):
    try:
        data = prepare_data(symbol, start_date, end_date, interval)
        if data is None:
            return None
        X, y, df_full = data
        # Approx bars per trading day (6.5h)
        bars_per_day = 7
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
            from sklearn.preprocessing import StandardScaler
            scaler = StandardScaler()
            X_train_s = scaler.fit_transform(X_train)
            X_test_s = scaler.transform(X_test)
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
            start_idx += test_bars
        if not all_trues:
            return None
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(all_trues, all_preds)
        return acc
    except Exception as e:
        return None

def main():
    print("Hourly Frequency Indian Stock AI")
    print("=" * 40)
    symbols = ["YESBANK.NS", "IDEA.NS", "SUZLON.NS", "RPOWER.NS", "PNB.NS",
               "CANBK.NS", "UNIONBANK.NS", "IDFCFIRSTB.NS", "GTLINFRA.NS", "RCOM.NS"]
    end_date = datetime.today()
    start_date = end_date - timedelta(days=30)  # last 30 days hourly data
    print(f"Period: {start_date.date()} to {end_date.date()} (60-min interval)")
    print(f"Stocks: {len(symbols)}")
    results = {}
    for sym in symbols:
        print(f"Processing {sym}...", end=' ', flush=True)
        acc = walk_forward(sym, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'),
                           interval='60m', train_days=10, test_days=5)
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
        # Regime insight example
        example = "YESBANK.NS"
        data = prepare_data(example, start_date.strftime('%Y-%m-%d'), end_date.strftime('%Y-%m-%d'), interval='60m')
        if data:
            X, y, df = data
            vol = df['volatility'].dropna()
            if len(vol) > 0:
                vol_median = vol.median()
                high_vol = vol > vol_median
                print(f"\nVolatility regime (example {example}):")
                print(f"  Median 20-bar volatility: {vol_median:.6f}")
                print(f"  High volatility periods: {high_vol.mean()*100:.1f}% of bars")
        # Position sizing example (inverse volatility weighting)
        if data:
            vol = df['volatility'].dropna()
            if len(vol) > 0:
                inv_vol = 1.0 / vol
                inv_vol = inv_vol.replace([np.inf, -np.inf], 0)
                weights = inv_vol / inv_vol.sum()
                print(f"  Sample inverse-vol weights (first 5): {weights.iloc[:5].values if hasattr(weights,'iloc') else weights[:5]}")
        import json
        with open('hourly_ai_results.json', 'w') as f:
            json.dump(results, f, indent=2)
        print("Results saved to hourly_ai_results.json")
    else:
        print("No successful runs.")

if __name__ == "__main__":
    main()