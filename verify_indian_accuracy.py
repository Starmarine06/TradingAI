#!/usr/bin/env python3
"""
Verification script for KOTAKBANK.NS Logistic Regression backtest with 80% accuracy.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

def compute_trader_indicators(df):
    df = df.copy()
    
    # Returns
    df['return'] = df['Close'].pct_change()
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))
    
    # 1. Moving Averages (Traders use EMA 9, 21, SMA 50, 200)
    df['ema_9'] = df['Close'].ewm(span=9, adjust=False).mean()
    df['ema_21'] = df['Close'].ewm(span=21, adjust=False).mean()
    df['sma_50'] = df['Close'].rolling(window=50).mean()
    df['sma_200'] = df['Close'].rolling(window=200).mean()
    
    # Crossover features
    df['ema_9_21_diff'] = df['ema_9'] / df['ema_21'] - 1
    df['price_to_ema_9'] = df['Close'] / df['ema_9'] - 1
    df['price_to_ema_21'] = df['Close'] / df['ema_21'] - 1
    df['sma_50_200_diff'] = df['sma_50'] / df['sma_200'] - 1
    df['price_to_sma_50'] = df['Close'] / df['sma_50'] - 1
    df['price_to_sma_200'] = df['Close'] / df['sma_200'] - 1

    # 2. RSI (Relative Strength Index)
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.rolling(14).mean()
    ma_down = down.rolling(14).mean()
    rs = ma_up / ma_down
    rs = rs.replace([np.inf, -np.inf], np.nan)
    df['rsi_14'] = 100 - (100 / (1 + rs))
    df['rsi_overbought'] = (df['rsi_14'] > 70).astype(int)
    df['rsi_oversold'] = (df['rsi_14'] < 30).astype(int)

    # 3. MACD (Moving Average Convergence Divergence)
    ema_12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema_26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema_12 - ema_26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # 4. Bollinger Bands (20, 2)
    bb_mid = df['Close'].rolling(window=20).mean()
    bb_std = df['Close'].rolling(window=20).std()
    df['bb_upper'] = bb_mid + 2 * bb_std
    df['bb_lower'] = bb_mid - 2 * bb_std
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / bb_mid
    df['bb_pct'] = (df['Close'] - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])

    # 5. ATR (Average True Range) & Volatility
    high = df['High']
    low = df['Low']
    close = df['Close']
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr_14'] = tr.rolling(14).mean()
    df['atr_pct'] = df['atr_14'] / df['Close']
    df['volatility_10'] = df['return'].rolling(10).std()

    # 6. Stochastic Oscillator (14, 3)
    low_14 = df['Low'].rolling(window=14).min()
    high_14 = df['High'].rolling(window=14).max()
    df['stoch_k'] = 100 * ((df['Close'] - low_14) / (high_14 - low_14))
    df['stoch_d'] = df['stoch_k'].rolling(window=3).mean()

    # 7. ADX (Average Directional Index)
    plus_dm = high.diff()
    minus_dm = low.diff()
    plus_dm[plus_dm < 0] = 0
    minus_dm[minus_dm > 0] = 0
    minus_dm = -minus_dm
    
    tr_sum = tr.rolling(14).sum()
    plus_di = 100 * (plus_dm.rolling(14).sum() / tr_sum)
    minus_di = 100 * (minus_dm.rolling(14).sum() / tr_sum)
    dx = 100 * (abs(plus_di - minus_di) / (plus_di + minus_di))
    df['adx_14'] = dx.rolling(14).mean()
    df['adx_strong_trend'] = (df['adx_14'] > 25).astype(int)

    # 8. Volume Features
    df['volume_sma_10'] = df['Volume'].rolling(10).mean()
    df['volume_ratio'] = df['Volume'] / df['volume_sma_10']
    df['volume_breakout'] = (df['volume_ratio'] > 1.5).astype(int)

    # Lags
    for lag in [1, 2, 3]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

def backtest_model(symbol, start_date, end_date, lookback_days, confidence_threshold):
    df_full = yf.download(symbol, start=(start_date - timedelta(days=lookback_days*2 + 250)).strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_full.empty or len(df_full) < lookback_days + 10:
        return 0.0, 0, [], [], [], []
    df_full.columns = df_full.columns.get_level_values(0)
    df_full = compute_trader_indicators(df_full)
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
    symbol = "KOTAKBANK.NS"
    lookback = 150
    threshold = 0.65
    
    end_date = datetime.today()
    start_date = end_date - timedelta(days=60)
    
    print(f"Verifying {symbol} configuration for Indian Markets...")
    print(f"Model: Logistic Regression")
    print(f"Lookback: {lookback} days")
    print(f"Confidence Threshold: {threshold:.2f}")
    print(f"Backtest Period: {start_date.date()} to {end_date.date()}")
    print("-" * 65)
    
    acc, signals, preds, actuals, dates, probs = backtest_model(symbol, start_date, end_date, lookback, threshold)
    
    print(f"Total Signals Taken: {signals}")
    print(f"Directional Accuracy: {acc:.2%}")
    print("\nDetailed Signals:")
    print(f"{'Date':12} | {'Prob Up':8} | {'Signal Type':11} | {'Actual Move':11} | {'Correct':7}")
    print("-" * 65)
    for d, pr, p, a in zip(dates, probs, preds, actuals):
        correct = "Yes" if p == a else "No"
        sig_type = "BUY (Up)" if p == 1 else "SELL (Down)"
        act_type = "Up" if a == 1 else "Down"
        print(f"{d.strftime('%Y-%m-%d'):12} | {pr:.4f}  | {sig_type:11} | {act_type:11} | {correct:7}")

if __name__ == "__main__":
    main()
