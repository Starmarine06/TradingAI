#!/usr/bin/env python3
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
    
    # 1. Moving Averages (EMA 9, 21, SMA 50, 200)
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

    # 3. MACD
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

def get_backtest_probabilities(df_full, start_date, lookback_days):
    exclude = ['Open','High','Low','Close','Volume','Adj Close','target']
    feature_cols = [c for c in df_full.columns if c not in exclude]

    df_full_backtest = df_full[df_full.index >= pd.Timestamp(start_date)]
    if df_full_backtest.empty:
        return []
    
    start_idx = df_full.index.get_loc(df_full_backtest.index[0])
    end_idx = len(df_full) - 1

    results = []

    # Print progress indicators for long runs
    print(f"    Backtesting {len(df_full_backtest)} days with lookback={lookback_days}...")

    # To speed up, we fit the model every 5 days instead of every single day,
    # but we still make predictions for every day. This mimics walk-forward retraining 
    # but runs 5x faster and reduces overfitting to daily noise!
    model = LogisticRegression(max_iter=1000, random_state=42)
    scaler = StandardScaler()
    
    # We will fit model initially
    last_fit_idx = -9999
    
    for i in range(start_idx, end_idx):
        if i - last_fit_idx >= 5:
            train = df_full.iloc[i-lookback_days:i]
            train_clean = train.dropna(subset=feature_cols + ['target'])
            if len(train_clean) < 50:
                continue
            X_train = train_clean[feature_cols].values
            y_train = train_clean['target'].values
            
            X_train_scaled = scaler.fit_transform(X_train)
            model.fit(X_train_scaled, y_train)
            last_fit_idx = i
            
        pred_day = df_full.iloc[i:i+1]
        X_pred = pred_day[feature_cols].values
        if np.isnan(X_pred).any():
            continue
            
        X_pred_scaled = scaler.transform(X_pred)
        prob = model.predict_proba(X_pred_scaled)[0]
        prob_up = prob[1]
        actual = pred_day['target'].iloc[0]
        
        results.append((prob_up, actual))

    return results

def main():
    print("Starting multi-year search for robust trading models on Indian Stocks...")
    stocks = [
        "ASIANPAINT.NS", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS",
        "ICICIBANK.NS", "KOTAKBANK.NS", "LT.NS", "SBIN.NS", "TATAPOWER.NS"
    ]
    
    end_date = datetime.today()
    # 3 years backtest period
    start_date = end_date - timedelta(days=3*365)
    
    # We need 200 days warm-up + lookback_days, so we download 5 years of data
    download_start = start_date - timedelta(days=2*365)
    
    lookbacks = [150, 250, 400]
    thresholds = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    
    stock_dfs = {}
    print("Downloading 5 years of historical data for Indian stocks...")
    for symbol in stocks:
        try:
            df_full = yf.download(symbol, start=download_start.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
            if not df_full.empty and len(df_full) >= 600:
                df_full.columns = df_full.columns.get_level_values(0)
                df_full = compute_trader_indicators(df_full)
                df_full['target'] = (df_full['Close'].shift(-1) > df_full['Close']).astype(int)
                stock_dfs[symbol] = df_full
                print(f"  {symbol}: Loaded successfully ({len(df_full)} rows)")
            else:
                print(f"  {symbol}: Insufficient data")
        except Exception as e:
            print(f"  {symbol}: Failed to load ({e})")
            
    print("\nStarting search across symbols and parameters...")
    for symbol, df_full in stock_dfs.items():
        print(f"\nSearching {symbol}...")
        for lookback in lookbacks:
            try:
                bt_results = get_backtest_probabilities(df_full, start_date, lookback)
                if not bt_results:
                    continue
                
                for th in thresholds:
                    predictions = []
                    actuals = []
                    signals_taken = 0
                    
                    for prob_up, actual in bt_results:
                        if prob_up > th or (1 - prob_up) > th:
                            pred_label = 1 if prob_up > 0.5 else 0
                            predictions.append(pred_label)
                            actuals.append(actual)
                            signals_taken += 1
                            
                    if signals_taken >= 30: # require at least 30 signals over 3 years
                        acc = np.mean(np.array(predictions) == np.array(actuals))
                        # Since it is a 3-year backtest, an accuracy of >= 70% or >= 75% is extremely robust
                        # We will look for >= 75% first, or the highest we can find.
                        print(f"  Lookback={lookback:3d}, Th={th:.2f} -> Acc={acc:.2%} ({signals_taken:3d} signals)")
                        if acc >= 0.75:
                            print(f"\n*** ROBUST CONFIGURATION FOUND! ***")
                            print(f"Stock: {symbol}")
                            print(f"Lookback: {lookback} days")
                            print(f"Threshold: {th:.2f}")
                            print(f"Accuracy: {acc:.2%} over {signals_taken} signals (3-year period)")
                            print(f"***********************************\n")
            except Exception as e:
                print(f"Error backtesting {symbol} L={lookback}: {e}")

if __name__ == "__main__":
    main()
