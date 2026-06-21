#!/usr/bin/env python3
print("DEBUG: Script started")
import sys
sys.stdout.flush()
sys.stderr.flush()
print("DEBUG: Script started", file=sys.stderr)
sys.stderr.flush()
with open("C:/Users/flame/Desktop/TradingAI/debug_out.txt", "w") as f:
    f.write("Script started\\n")
"""
Backtest with enhanced feature set.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except ImportError:
    HAS_XGB = False
    print("XGBoost not installed, skipping.")
import warnings
warnings.filterwarnings('ignore')

def compute_features_enhanced(df):
    df = df.copy()
    # Returns
    df['return'] = df['Close'].pct_change()
    # Log returns
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))

    # Moving averages
    for window in [5, 10, 20, 50, 100]:
        df[f'sma_{window}'] = df['Close'].rolling(window).mean()
        df[f'ema_{window}'] = df['Close'].ewm(span=window, adjust=False).mean()
        # Price relative to SMA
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
    # MACD with different parameters
    ema8 = df['Close'].ewm(span=8, adjust=False).mean()
    ema17 = df['Close'].ewm(span=17, adjust=False).mean()
    df['macd_8_17'] = ema8 - ema17
    df['macd_signal_8_17'] = df['macd_8_17'].ewm(span=9, adjust=False).mean()
    df['macd_hist_8_17'] = df['macd_8_17'] - df['macd_signal_8_17']

    # Bollinger Bands (multiple std dev)
    for std in [1.5, 2, 2.5]:
        bb_mid = df['Close'].rolling(20).mean()
        bb_std = df['Close'].rolling(20).std()
        df[f'bb_upper_{std}'] = bb_mid + std * bb_std
        df[f'bb_lower_{std}'] = bb_mid - std * bb_std
        df[f'bb_width_{std}'] = (df[f'bb_upper_{std}'] - df[f'bb_lower_{std}']) / bb_mid
        df[f'bb_pos_{std}'] = (df['Close'] - df[f'bb_lower_{std}']) / (df[f'bb_upper_{std}'] - df[f'bb_lower_{std}'])

    # Volatility (multiple windows)
    for window in [5, 10, 20]:
        df[f'volatility_{window}'] = df['return'].rolling(window).std()

    # Volume indicators
    df['volume_change'] = df['Volume'].pct_change()
    df['volume_sma_10'] = df['Volume'].rolling(10).mean()
    df['volume_ratio'] = df['Volume'] / df['volume_sma_10']

    # Price patterns
    df['high_low_ratio'] = df['High'] / df['Low']
    df['close_open_ratio'] = df['Close'] / df['Open']

    # Lag returns (more lags)
    for lag in [1,2,3,5,10]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)
        df[f'log_return_lag{lag}'] = df['log_return'].shift(lag)

    # Lagged volatility
    for lag in [1,2,3]:
        df[f'volatility_lag{lag}'] = df['volatility_10'].shift(lag)

    # Replace infinities and NaN with 0 for now; we'll drop rows later
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    # For simplicity, fill NaN with 0 for columns that are ratios or differences where 0 makes sense
    # But we'll instead drop rows with any NaN in features later.
    return df

def prepare_data_for_backtest(symbol, start_date, end_date):
    df = yf.download(symbol, start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df.empty:
        return None, None, None
    df.columns = df.columns.get_level_values(0)
    df = compute_features_enhanced(df)
    df['sentiment'] = 0.0  # placeholder
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    return None, None, df

def backtest_model(symbol, model_name, start_date, end_date, lookback_days=250):
    df_full = yf.download(symbol, start=(start_date - timedelta(days=lookback_days*2)).strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_full.empty:
        return 0.0, [], []
    df_full.columns = df_full.columns.get_level_values(0)
    df_full = compute_features_enhanced(df_full)
    df_full['sentiment'] = 0.0
    df_full['target'] = (df_full['Close'].shift(-1) > df_full['Close']).astype(int)

    # Define feature columns: exclude OHLCV, Adj Close, target, and also date if present
    exclude = ['Open','High','Low','Close','Volume','Adj Close','target']
    if 'date' in df_full.columns:
        exclude.append('date')
    feature_cols = [c for c in df_full.columns if c not in exclude]

    predictions = []
    actuals = []
    dates = []

    start_idx = lookback_days
    end_idx = len(df_full) - 1

    for i in range(start_idx, end_idx):
        train = df_full.iloc[i-lookback:i]
        pred_day = df_full.iloc[i:i+1]

        # Drop rows with NaN in features or target
        train_clean = train.dropna(subset=feature_cols + ['target'])
        if len(train_clean) < 20:  # need more samples due to more features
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
            model = RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42, n_jobs=1)
        elif model_name == 'gb':
            model = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42)
        elif model_name == 'xgb' and HAS_XGB:
            model = XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                 subsample=0.8, colsample_byleaf=0.8,
                                 random_state=42, n_jobs=1)
        else:
            continue

        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_pred_scaled)[0]
        prob = model.predict_proba(X_pred_scaled)[0]
        prob_up = prob[1]

        pred_label = 1 if prob_up > 0.5 else 0
        actual = pred_day['target'].iloc[0]

        predictions.append(pred_label)
        actuals.append(actual)
        dates.append(pred_day.index[0])

    if len(predictions) == 0:
        return 0.0, [], []
    accuracy = np.mean(np.array(predictions) == np.array(actuals))
    return accuracy, predictions, actuals, dates

if __name__ == "__main__":
    symbol = "YESBANK.NS"
    end_date = datetime.today()
    start_date = end_date - timedelta(days=60)  # last 60 days for backtest
    lookback = 250

    print(f"Backtesting {symbol} with enhanced features from {start_date.date()} to {end_date.date()} with lookback {lookback} days")
    sys.stdout.flush()
    sys.stderr.flush()

    models = ['logistic', 'rf', 'gb']
    if HAS_XGB:
        models.append('xgb')
    for model_name in models:
        acc, preds, actuals, dates = backtest_model(symbol, model_name, start_date, end_date, lookback)
        print(f"{model_name.upper()} accuracy: {acc:.2%} over {len(preds)} predictions")
        sys.stdout.flush()
        sys.stderr.flush()
        if len(preds) > 0:
            preds_arr = np.array(preds)
            actuals_arr = np.array(actuals)
            up_pred = preds_arr == 1
            up_actual = actuals_arr == 1
            if up_pred.any() and up_actual.any():
                precision = np.sum(up_pred & up_actual) / np.sum(up_pred)
                recall = np.sum(up_pred & up_actual) / np.sum(up_actual)
                print(f"  Precision (up): {precision:.2%}, Recall (up): {recall:.2%}")
                sys.stdout.flush()
    print("Script finished")
    sys.stdout.flush()
    sys.stderr.flush()
        print("Script finished")
        sys.stdout.flush()
        sys.stderr.flush()
                sys.stderr.flush()    print("Script finished")
    sys.stdout.flush()
    sys.stderr.flush()
