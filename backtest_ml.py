#!/usr/bin/env python3
"""
Backtest the ML model's predictive accuracy for next-day direction.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import warnings
warnings.filterwarnings('ignore')

def compute_features(df):
    df = df.copy()
    # Returns
    df['return'] = df['Close'].pct_change()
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
    # Volatility (5‑day std of returns)
    df['volatility'] = df['return'].rolling(5).std()
    # Volume change
    df['vol_change'] = df['Volume'].pct_change()
    # Lag returns
    for lag in [1,2,3]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df

def prepare_data_for_backtest(symbol, start_date, end_date):
    """
    Download data and compute features, target, and return X, y, df.
    Does not drop NaN in features; that will be handled in the training loop.
    """
    df = yf.download(symbol, start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df.empty:
        return None, None, None
    # Flatten multi-index columns
    df.columns = df.columns.get_level_values(0)
    df = compute_features(df)
    # Add date column for sentiment (we'll skip sentiment for speed in backtest)
    df['date'] = df.index.date
    df['sentiment'] = 0.0  # placeholder
    df.drop(columns=['date'], inplace=True)
    # Target: next day's close > today's close
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    return None, None, df  # we'll return df and let caller extract features

def backtest_model(symbol, model_name, start_date, end_date, lookback_days=250):
    """
    Walk-forward backtest: for each day from start_date+lookback to end_date-1,
    train on the previous lookback_days days, predict the next day.
    Returns accuracy and predictions.
    """
    # Download full history
    df_full = yf.download(symbol, start=(start_date - timedelta(days=lookback_days*2)).strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_full.empty:
        return 0.0, [], []
    df_full.columns = df_full.columns.get_level_values(0)
    df_full = compute_features(df_full)
    df_full['sentiment'] = 0.0
    df_full['target'] = (df_full['Close'].shift(-1) > df_full['Close']).astype(int)

    # Define feature columns
    feature_cols = [c for c in df_full.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]

    # We'll iterate over each prediction day
    predictions = []
    actuals = []
    dates = []

    # Start from the first day we have enough lookback data
    start_idx = lookback_days  # zero-indexed, we need at least lookback_days before to train
    end_idx = len(df_full) - 1  # we predict up to the second-to-last day (since target is next day)

    for i in range(start_idx, end_idx):
        # Training data: from i-lookback to i-1 (inclusive)
        train = df_full.iloc[i-lookback:i]
        # Prediction day: i
        pred_day = df_full.iloc[i:i+1]

        # Drop rows with NaN in features or target in training set
        train_clean = train.dropna(subset=feature_cols + ['target'])
        if len(train_clean) < 10:  # need minimum samples
            continue
        X_train = train_clean[feature_cols].values
        y_train = train_clean['target'].values

        # Prepare prediction day features
        X_pred = pred_day[feature_cols].values
        # If any NaN in prediction features, skip
        if np.isnan(X_pred).any():
            continue

        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_pred_scaled = scaler.transform(X_pred)

        # Choose model
        if model_name == 'logistic':
            model = LogisticRegression(max_iter=1000, random_state=42)
        elif model_name == 'rf':
            model = RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42, n_jobs=1)
        elif model_name == 'gb':
            model = GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42)
        else:
            raise ValueError(f"Unknown model: {model_name}")

        model.fit(X_train_scaled, y_train)
        pred = model.predict(X_pred_scaled)[0]
        prob = model.predict_proba(X_pred_scaled)[0]
        prob_up = prob[1]

        # We consider a prediction as "up" if prob_up > 0.5
        pred_label = 1 if prob_up > 0.5 else 0
        actual = pred_day['target'].iloc[0]

        predictions.append(pred_label)
        actuals.append(actual)
        dates.append(pred_day.index[0])  # index is date

    if len(predictions) == 0:
        return 0.0, [], []
    accuracy = np.mean(np.array(predictions) == np.array(actuals))
    return accuracy, predictions, actuals, dates

if __name__ == "__main__":
    symbol = "YESBANK.NS"
    end_date = datetime.today()
    start_date = end_date - timedelta(days=60)  # last 60 days for backtest
    lookback = 250  # use 250 days lookback

    print(f"Backtesting {symbol} from {start_date.date()} to {end_date.date()} with lookback {lookback} days")

    for model_name in ['logistic', 'rf', 'gb']:
        acc, preds, actuals, dates = backtest_model(symbol, model_name, start_date, end_date, lookback)
        print(f"{model_name.upper()} accuracy: {acc:.2%} over {len(preds)} predictions")
        if len(preds) > 0:
            # Also compute precision, recall for up predictions
            preds_arr = np.array(preds)
            actuals_arr = np.array(actuals)
            up_pred = preds_arr == 1
            up_actual = actuals_arr == 1
            if up_pred.any():
                precision = np.sum(up_pred & up_actual) / np.sum(up_pred)
                recall = np.sum(up_pred & up_actual) / np.sum(up_actual) if np.sum(up_actual) > 0 else 0
                print(f"  Precision (up): {precision:.2%}, Recall (up): {recall:.2%}")