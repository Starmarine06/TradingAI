#!/usr/bin/env python3
"""
Backtest regression model for predicting next-day return.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
try:
    from xgboost import XGBRegressor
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
    df['log_return'] = np.log(df['Close'] / df['Close'].shift(1))

    # Moving averages and price ratios
    for window in [5, 10, 20]:
        df[f'sma_{window}'] = df['Close'].rolling(window).mean()
        df[f'ema_{window}'] = df['Close'].ewm(span=window, adjust=False).mean()
        df[f'close_to_sma_{window}'] = df['Close'] / df[f'sma_{window}'] - 1

    # RSI
    for period in [6, 14]:
        delta = df['Close'].diff()
        up = delta.clip(lower=0)
        down = -delta.clip(upper=0)
        ma_up = up.rolling(period).mean()
        ma_down = down.rolling(period).mean()
        rs = ma_up / ma_down
        rs = rs.replace([np.inf, -np.inf], np.nan)
        df[f'rsi_{period}'] = 100 - (100 / (1 + rs))

    # MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']

    # Bollinger Band width
    bb_mid = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_width'] = (bb_mid + 2*bb_std - (bb_mid - 2*bb_std)) / bb_mid

    # Volatility
    df['volatility'] = df['return'].rolling(5).std()

    # Volume change
    df['volume_change'] = df['Volume'].pct_change()

    # Lag returns
    for lag in [1,2,3]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

def prepare_data_for_backtest(symbol, start_date, end_date):
    df = yf.download(symbol, start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df.empty:
        return None, None, None
    df.columns = df.columns.get_level_values(0)
    df = compute_features_enhanced(df)
    df['sentiment'] = 0.0
    df['target_return'] = df['Close'].shift(-1) / df['Close'] - 1  # next day's return
    return None, None, df

def backtest_regression(symbol, model_name, start_date, end_date, lookback_days=250):
    df_full = yf.download(symbol, start=(start_date - timedelta(days=lookback_days*2)).strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_full.empty:
        return 0.0, [], []
    df_full.columns = df_full.columns.get_level_values(0)
    df_full = compute_features_enhanced(df_full)
    df_full['sentiment'] = 0.0
    df_full['target_return'] = df_full['Close'].shift(-1) / df_full['Close'] - 1

    exclude = ['Open','High','Low','Close','Volume','Adj Close','target_return']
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

        train_clean = train.dropna(subset=feature_cols + ['target_return'])
        if len(train_clean) < 20:
            continue
        X_train = train_clean[feature_cols].values
        y_train = train_clean['target_return'].values

        X_pred = pred_day[feature_cols].values
        if np.isnan(X_pred).any():
            continue

        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_pred_scaled = scaler.transform(X_pred)

        if model_name == 'linear':
            model = LinearRegression()
        elif model_name == 'ridge':
            model = Ridge(alpha=1.0)
        elif model_name == 'lasso':
            model = Lasso(alpha=0.01)
        elif model_name == 'rf':
            model = RandomForestRegressor(n_estimators=200, max_depth=7, random_state=42, n_jobs=1)
        elif model_name == 'gb':
            model = GradientBoostingRegressor(n_estimators=200, max_depth=3, random_state=42)
        elif model_name == 'xgb' and HAS_XGB:
            model = XGBRegressor(n_estimators=200, max_depth=3, learning_rate=0.1,
                                 subsample=0.8, colsample_byleaf=0.8,
                                 random_state=42, n_jobs=1)
        else:
            continue

        model.fit(X_train_scaled, y_train)
        pred_return = model.predict(X_pred_scaled)[0]
        actual_return = pred_day['target_return'].iloc[0]

        predictions.append(pred_return)
        actuals.append(actual_return)
        dates.append(pred_day.index[0])

    if len(predictions) == 0:
        return 0.0, [], []
    # Calculate R-squared
    ss_res = np.sum((np.array(actuals) - np.array(predictions)) ** 2)
    ss_tot = np.sum((np.array(actuals) - np.mean(actuals)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0
    return r2, predictions, actuals, dates

if __name__ == "__main__":
    symbol = "YESBANK.NS"
    end_date = datetime.today()
    start_date = end_date - timedelta(days=60)
    lookback = 250

    print(f"Regression backtest for {symbol} from {start_date.date()} to {end_date.date()} with lookback {lookback} days")

    for model_name in ['linear', 'ridge', 'lasso', 'rf', 'gb']:
        r2, preds, actuals, dates = backtest_regression(symbol, model_name, start_date, end_date, lookback)
        print(f"{model_name.upper()} R-squared: {r2:.4f}")
        if len(preds) > 0:
            preds_arr = np.array(preds)
            actuals_arr = np.array(actuals)
            mae = np.mean(np.abs(preds_arr - actuals_arr))
            print(f"  MAE: {mae:.6f}")
            # Determine directional accuracy if we use a threshold of 0
            pred_direction = (preds_arr > 0).astype(int)
            actual_direction = (actuals_arr > 0).astype(int)
            dir_acc = np.mean(pred_direction == actual_direction)
            print(f"  Directional accuracy: {dir_acc:.2%}")