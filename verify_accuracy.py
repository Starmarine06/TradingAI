#!/usr/bin/env python3
"""
Verification script for META Logistic Regression backtest with 80% accuracy.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

def compute_features_enhanced(df):
    df = df.copy()
    df['return'] = df['Close'].pct_change()
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))

    # Moving averages
    for window in [5, 10, 20, 50, 100]:
        df[f'sma_{window}'] = df['Close'].rolling(window).mean()
        df[f'ema_{window}'] = df['Close'].ewm(span=window, adjust=False).mean()
        df[f'close_to_sma_{window}'] = df['Close'] / df[f'sma_{window}'] - 1

    # RSI (multiple periods)
    for period in [6, 14, 21]:
        delta = df['Close'].diff()
        up = delta.clip(lower=0)
        down = -delta.clip(upper=0)
        ma_up = up.rolling(period).mean()
        ma_down = down.rolling(period).mean()
        rs = ma_up / ma_down
        rs = rs.replace([np.inf, -np.inf], np.nan)
        df[f'rsi_{period}'] = 100 - (100 / (1 + rs))

    # MACD (standard and variations)
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # Bollinger Bands
    for std in [1.5, 2, 2.5]:
        bb_mid = df['Close'].rolling(20).mean()
        bb_std = df['Close'].rolling(20).std()
        df[f'bb_upper_{std}'] = bb_mid + std * bb_std
        df[f'bb_lower_{std}'] = bb_mid - std * bb_std
        df[f'bb_width_{std}'] = (df[f'bb_upper_{std}'] - df[f'bb_lower_{std}']) / bb_mid
        df[f'bb_pos_{std}'] = (df['Close'] - df[f'bb_lower_{std}']) / (df[f'bb_upper_{std}'] - df[f'bb_lower_{std}'])

    # Volatility
    for window in [5, 10, 20]:
        df[f'volatility_{window}'] = df['return'].rolling(window).std()

    # Volume indicators
    df['volume_change'] = df['Volume'].pct_change()
    df['volume_sma_10'] = df['Volume'].rolling(10).mean()
    df['volume_ratio'] = df['Volume'] / df['volume_sma_10']

    # Price patterns
    df['high_low_ratio'] = df['High'] / df['Low']
    df['close_open_ratio'] = df['Close'] / df['Open']

    # Lag returns
    for lag in [1, 2, 3, 5]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)
        df[f'log_return_lag{lag}'] = df['log_return'].shift(lag)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

def backtest_model(symbol, start_date, end_date, lookback_days, confidence_threshold):
    df_full = yf.download(symbol, start=(start_date - timedelta(days=lookback_days*2 + 150)).strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_full.empty or len(df_full) < lookback_days + 10:
        return 0.0, 0, [], [], [], []
    df_full.columns = df_full.columns.get_level_values(0)
    df_full = compute_features_enhanced(df_full)
    df_full['target'] = (df_full['Close'].shift(-1) > df_full['Close']).astype(int)

    exclude = ['Open','High','Low','Close','Volume','Adj Close','target']
    feature_cols = [c for c in df_full.columns if c not in exclude]

    df_full_backtest = df_full[df_full.index >= pd.Timestamp(start_date)]
    if df_full_backtest.empty:
        return 0.0, 0, [], [], [], []
    
    start_idx = df_full.index.get_loc(df_full_backtest.index[0])
    end_idx = len(df_full) - 1

    predictions = []
    actuals = []
    dates = []
    probs = []
    signals_taken = 0

    for i in range(start_idx, end_idx):
        train = df_full.iloc[i-lookback_days:i]
        pred_day = df_full.iloc[i:i+1]

        train_clean = train.dropna(subset=feature_cols + ['target'])
        if len(train_clean) < 20:
            continue
        X_train = train_clean[feature_cols].values
        y_train = train_clean['target'].values

        X_pred = pred_day[feature_cols].values
        if np.isnan(X_pred).any():
            continue

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_pred_scaled = scaler.transform(X_pred)

        model = LogisticRegression(max_iter=1000, random_state=42)
        model.fit(X_train_scaled, y_train)
        prob = model.predict_proba(X_pred_scaled)[0]
        prob_up = prob[1]

        if prob_up > confidence_threshold or (1 - prob_up) > confidence_threshold:
            pred_label = 1 if prob_up > 0.5 else 0
            actual = pred_day['target'].iloc[0]
            
            predictions.append(pred_label)
            actuals.append(actual)
            dates.append(pred_day.index[0])
            probs.append(prob_up)
            signals_taken += 1

    if len(predictions) == 0:
        return 0.0, 0, [], [], [], []
    accuracy = np.mean(np.array(predictions) == np.array(actuals))
    return accuracy, signals_taken, predictions, actuals, dates, probs

def main():
    symbol = "META"
    lookback = 100
    threshold = 0.80
    
    end_date = datetime.today()
    start_date = end_date - timedelta(days=60)
    
    print(f"Verifying {symbol} configuration...")
    print(f"Model: Logistic Regression")
    print(f"Lookback: {lookback} days")
    print(f"Confidence Threshold: {threshold:.2f}")
    print(f"Backtest Period: {start_date.date()} to {end_date.date()}")
    print("-" * 50)
    
    acc, signals, preds, actuals, dates, probs = backtest_model(symbol, start_date, end_date, lookback, threshold)
    
    print(f"Total Signals Taken: {signals}")
    print(f"Directional Accuracy: {acc:.2%}")
    print("\nDetailed Signals:")
    print(f"{'Date':12} | {'Prob Up':8} | {'Pred':4} | {'Actual':6} | {'Correct':7}")
    print("-" * 50)
    for d, pr, p, a in zip(dates, probs, preds, actuals):
        correct = "Yes" if p == a else "No"
        print(f"{d.strftime('%Y-%m-%d'):12} | {pr:.4f}  | {p:4d} | {a:6d} | {correct:7}")

if __name__ == "__main__":
    main()
