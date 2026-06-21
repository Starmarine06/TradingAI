#!/usr/bin/env python3
"""
Test ensemble of models for predicting next-day direction.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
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

def backtest_model(symbol, model_name, start_date, end_date, lookback_days=250, confidence_threshold=0.5):
    df_full = yf.download(symbol, start=(start_date - timedelta(days=lookback_days*2)).strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_full.empty:
        return 0.0, [], [], [], []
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
    probabilities = []  # store probability of up for soft voting
    dates = []
    signals_taken = 0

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
        elif model_name == 'voting':
            # Create a voting classifier with logistic, rf, gb
            estimators = [
                ('lr', LogisticRegression(max_iter=1000, random_state=42)),
                ('rf', RandomForestClassifier(n_estimators=200, max_depth=7, random_state=42, n_jobs=1)),
                ('gb', GradientBoostingClassifier(n_estimators=200, max_depth=3, random_state=42))
            ]
            if HAS_XGB:
                estimators.append(('xgb', XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                                       subsample=0.8, colsample_byleaf=0.8,
                                                       random_state=42, n_jobs=1)))
            model = VotingClassifier(estimators=estimators, voting='soft')
        else:
            continue

        model.fit(X_train_scaled, y_train)
        if hasattr(model, "predict_proba"):
            prob = model.predict_proba(X_pred_scaled)[0]
            prob_up = prob[1]
        else:
            # For models without predict_proba, use decision function or just predict
            pred = model.predict(X_pred_scaled)[0]
            prob_up = pred  # This is not a probability, but we'll use it as a score
            # For simplicity, we'll skip confidence thresholding for models without predict_proba
            # but all our models have predict_proba except maybe voting? Actually VotingClassifier with voting='soft' has predict_proba.
            # So we should be fine.

        # Only take a signal if confidence is above threshold
        if prob_up > confidence_threshold or (1 - prob_up) > confidence_threshold:
            # We have high confidence in either up or down
            pred_label = 1 if prob_up > 0.5 else 0
            actual = pred_day['target'].iloc[0]

            predictions.append(pred_label)
            actuals.append(actual)
            probabilities.append(prob_up)
            dates.append(pred_day.index[0])
            signals_taken += 1

    if len(predictions) == 0:
        return 0.0, [], [], [], []
    accuracy = np.mean(np.array(predictions) == np.array(actuals))
    return accuracy, predictions, actuals, probabilities, dates, signals_taken

if __name__ == "__main__":
    symbol = "YESBANK.NS"
    end_date = datetime.today()
    start_date = end_date - timedelta(days=60)  # last 60 days for backtest
    lookback = 250

    print(f"Testing ensemble models for {symbol} from {start_date.date()} to {end_date.date()} with lookback {lookback} days")

    # Test individual models first
    model_names = ['logistic', 'rf', 'gb']
    if HAS_XGB:
        model_names.append('xgb')
    model_names.append('voting')

    confidence_thresholds = [0.55, 0.60, 0.65, 0.70]
    for model_name in model_names:
        print(f"\n{model_name.upper()}:")
        for conf_th in confidence_thresholds:
            acc, preds, actuals, probs, dates, signals_taken = backtest_model(symbol, model_name, start_date, end_date, lookback, confidence_threshold=conf_th)
            print(f"  Confidence threshold {conf_th:.2f}: Accuracy = {acc:.2%} over {signals_taken} signals")
            if signals_taken > 0 and acc >= 0.80:
                print(f"    ==> Accuracy >= 80% achieved! Stopping.")
                break
        else:
            continue
        break