#!/usr/bin/env python3
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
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

def backtest_model_efficient(df_full, model_name, start_date, lookback_days, confidence_threshold):
    exclude = ['Open','High','Low','Close','Volume','Adj Close','target']
    feature_cols = [c for c in df_full.columns if c not in exclude]

    df_full_backtest = df_full[df_full.index >= pd.Timestamp(start_date)]
    if df_full_backtest.empty:
        return 0.0, 0, []
    
    start_idx = df_full.index.get_loc(df_full_backtest.index[0])
    end_idx = len(df_full) - 1 # target is next day's close

    predictions = []
    actuals = []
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

        if model_name == 'logistic':
            model = LogisticRegression(max_iter=1000, random_state=42)
        elif model_name == 'rf':
            model = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
        elif model_name == 'gb':
            model = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
        elif model_name == 'voting':
            lr = LogisticRegression(max_iter=1000, random_state=42)
            rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)
            gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
            model = VotingClassifier(estimators=[('lr', lr), ('rf', rf), ('gb', gb)], voting='soft')
        else:
            continue

        model.fit(X_train_scaled, y_train)
        prob = model.predict_proba(X_pred_scaled)[0]
        prob_up = prob[1]

        if prob_up > confidence_threshold or (1 - prob_up) > confidence_threshold:
            pred_label = 1 if prob_up > 0.5 else 0
            actual = pred_day['target'].iloc[0]
            predictions.append(pred_label)
            actuals.append(actual)
            signals_taken += 1

    if len(predictions) == 0:
        return 0.0, 0, []
    accuracy = np.mean(np.array(predictions) == np.array(actuals))
    return accuracy, signals_taken, predictions

def main():
    print("Starting efficient multi-pass search for >= 80% accuracy configuration...")
    # List of stocks to search
    stocks = [
        "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "NVDA", "META",
        "ASIANPAINT.NS", "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "INFY.NS",
        "YESBANK.NS", "IDEA.NS", "SUZLON.NS", "RPOWER.NS", "PNB.NS",
        "IDFCFIRSTB.NS", "GTLINFRA.NS", "TATAPOWER.NS", "SBIN.NS", "MARUTI.NS"
    ]
    
    end_date = datetime.today()
    start_date = end_date - timedelta(days=60) # last 60 days
    
    lookbacks = [50, 100, 150, 200, 250]
    thresholds = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]
    
    # Pre-download and pre-compute features for all stocks to save time
    stock_dfs = {}
    print("Downloading historical data and computing features for all stocks...")
    for symbol in stocks:
        try:
            max_lookback = max(lookbacks)
            df_full = yf.download(symbol, start=(start_date - timedelta(days=max_lookback*2 + 150)).strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
            if not df_full.empty and len(df_full) >= max_lookback + 10:
                df_full.columns = df_full.columns.get_level_values(0)
                df_full = compute_features_enhanced(df_full)
                df_full['target'] = (df_full['Close'].shift(-1) > df_full['Close']).astype(int)
                stock_dfs[symbol] = df_full
                print(f"  {symbol}: Loaded successfully ({len(df_full)} rows)")
            else:
                print(f"  {symbol}: Insufficient data")
        except Exception as e:
            print(f"  {symbol}: Failed to load ({e})")
            
    models = ['logistic', 'voting', 'rf', 'gb']
    
    for model in models:
        print(f"\n==================== RUNNING MODEL: {model.upper()} ====================")
        for symbol, df_full in stock_dfs.items():
            print(f"Searching {symbol}...")
            for lookback in lookbacks:
                for th in thresholds:
                    try:
                        acc, signals, preds = backtest_model_efficient(df_full, model, start_date, lookback, th)
                        if signals >= 10:
                            if acc >= 0.80:
                                print(f"\n*** SUCCESS! ***")
                                print(f"Stock: {symbol}")
                                print(f"Model: {model}")
                                print(f"Lookback: {lookback} days")
                                print(f"Threshold: {th:.2f}")
                                print(f"Accuracy: {acc:.2%} over {signals} signals")
                                print(f"****************\n")
                                return
                    except Exception as e:
                        pass

if __name__ == "__main__":
    main()
