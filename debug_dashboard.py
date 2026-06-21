#!/usr/bin/env python3
"""
Debug version of trading dashboard with detailed logging.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import json
import os
import pickle
from datetime import datetime, timedelta
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

print("Starting debug dashboard...")

# Files to persist state
STATE_FILE = 'portfolio.json'
MODEL_FILE = 'model.pkl'
SCALER_FILE = 'scaler.pkl'

def load_state():
    print("Loading state...")
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    return {"symbol": None, "shares": 0, "entry_price": 0.0, "invested": 0.0}

def save_state(state):
    print("Saving state...")
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=2)

def load_model():
    """Load persisted model and scaler, or initialize new ones."""
    print("Loading model...")
    if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE):
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        with open(SCALER_FILE, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    else:
        # Initialize model with warm_start for incremental learning
        print("Initializing new model...")
        model = RandomForestClassifier(
            warm_start=True,
            n_estimators=200,
            max_depth=7,
            random_state=42,
            n_jobs=-1
        )
        scaler = StandardScaler()
        return model, scaler

def save_model(model, scaler):
    print("Saving model...")
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)

def compute_features(df):
    print("Computing features...")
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
    bb_std = df['Close'].rolling(20)-std()
    df['bb_width'] = (bb_mid + 2*bb_std - (bb_mid - 2*bb_std)) / bb_mid
    # Volatility (5‑day std of returns)
    df['volatility'] = df['return'].rolling(5).std()
    # Volume change
    df['vol_change'] = df['Volume'].pct_change()
    # Lag returns
    for lag in [1,2,3]:
        df[f'return_lag{lag}'] = df['return'].shift(lag)
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    print("Features computed.")
    return df

def prepare_data(symbol, days=250):
    print(f"Preparing data for {symbol}...")
    end = datetime.today()
    start = end - timedelta(days=days+10)  # extra for indicators
    print(f"Downloading from {start} to {end}")
    df = yf.download(symbol, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    print(f"Downloaded df shape: {df.shape}")
    # Flatten multi-index columns (e.g., ('Close', 'YESBANK.NS') -> 'Close')
    df.columns = df.columns.get_level_values(0)
    print(f"Flattened columns: {df.columns.tolist()}")
    if df.empty or len(df) < 50:
        print("DataFrame empty or too small")
        return None, None, None
    df = compute_features(df)
    # Add date column for sentiment merge
    df['date'] = df.index.date
    unique_dates = df['date'].unique()
    sentiment_map = {}
    # Extract a readable name from symbol (remove .NS)
    base_name = symbol.replace('.NS', '')
    print(f"Processing {len(unique_dates)} unique dates for sentiment...")
    for d in unique_dates:
        date_str = d.strftime('%Y-%m-%d')
        # Use either scraped sentiment or API placeholder; here we prefer scraped.
        sentiment = 0.0  # Simplify for debugging
        sentiment_map[date_str] = sentiment
    df['sentiment'] = df['date'].apply(lambda d: sentiment_map.get(d.strftime('%Y-%m-%d'), 0.0))
    df.drop(columns=['date'], inplace=True)
    # Target: next day's close > today's close
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    print(f"Added target column. Shape: {df.shape}")
    # Create training dataset where target is not NaN
    train_df = df.dropna(subset=['target']).copy()
    print(f"Train df shape (after dropping NaN target): {train_df.shape}")
    if train_df.empty:
        print("Train df is empty after dropping NaN target")
        return None, None, None
    feature_cols = [c for c in train_df.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
    print(f"Feature columns: {feature_cols}")
    X = train_df[feature_cols].values
    y = train_df['target'].values
    print(f"X shape: {X.shape}, y shape: {y.shape}")
    return X, y, df  # return df with all rows (including today with NaN target)

def main():
    print("=== Indian Stock Trading Dashboard (Debug) ===")
    # Ask user for symbol and budget
    symbol = "YESBANK.NS"  # Hardcoded for debugging
    if not symbol.endswith('.NS'):
        symbol = symbol + '.NS'
    budget = 500.0  # Hardcoded for debugging

    print(f"Symbol: {symbol}, Budget: {budget}")

    state = load_state()
    print(f"Loaded state: {state}")
    # If symbol changed, reset state
    if state.get("symbol") != symbol:
        state = {"symbol": symbol, "shares": 0, "entry_price": 0.0, "invested": 0.0}
        save_state(state)

    # Fetch latest price
    print("Fetching latest price...")
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period='2d')
    if hist.empty:
        print("Error: Could not fetch data for", symbol)
        return
    # Drop NaN closes (e.g., if latest bar not yet available)
    close_series = hist['Close'].dropna()
    if close_series.empty:
        print("Error: No valid close prices found for", symbol)
        return
    current_price = close_series.iloc[-1]
    prev_close = close_series.iloc[-2] if len(close_series) > 1 else current_price
    print(f"Current price: {current_price}, Previous close: {prev_close}")

    # Prepare data and update model incrementally
    print("Calling prepare_data...")
    data = prepare_data(symbol, days=250)
    if data is None:
        print("Error: Insufficient data for modeling.")
        return
    X, y, df_full = data
    print(f"prepare_data returned: X shape {X.shape}, y shape {y.shape}, df_full shape {df_full.shape}")

    # Load or create model & scaler
    print("Loading model...")
    model, scaler = load_model()
    # Fit scaler on all data (could also update incrementally, but refitting is fine)
    print("Fitting scaler...")
    X_scaled = scaler.fit_transform(X)
    print(f"X_scaled shape: {X_scaled.shape}")
    # Incremental learning via warm_start: increase n_estimators slightly each run to add trees
    # Ensure we don't exceed a reasonable limit
    max_estimators = 1000
    if model.n_estimators < max_estimators:
        model.n_estimators += 50  # add 50 trees each run
        print(f"Increased n_estimators to {model.n_estimators}")
    print("Fitting model...")
    model.fit(X_scaled, y)
    print("Model fitted.")
    # Save updated model and scaler
    save_model(model, scaler)

    # Predict today using the last row
    print("Preparing for prediction...")
    feature_cols = [c for c in df_full.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
    X_last = df_full[feature_cols].iloc[-1:].values
    X_last_scaled = scaler.transform(X_last)
    print(f"X_last shape: {X_last.shape}")
    pred = model.predict(X_last_scaled)[0]
    prob = model.predict_proba(X_last_scaled)[0]
    prob_up = prob[1]  # probability of upward move
    print(f"Prediction: {pred}, Probability up: {prob_up}")

    # Determine action
    action = "HOLD"
    reason = ""
    shares = state["shares"]
    entry_price = state["entry_price"]
    invested = state["invested"]
    current_value = shares * current_price
    profit_loss = current_value - invested if shares > 0 else 0.0
    profit_pct = (profit_loss / invested * 100) if invested > 0 else 0.0

    if shares == 0:
        # No position – consider buying if model predicts up and confidence > threshold
        if pred == 1 and prob_up > 0.55:  # modest confidence
            # Calculate how many shares we can buy with budget
            max_shares = int(budget // current_price)
            if max_shares > 0:
                action = "BUY"
                reason = f"Model predicts up (prob={prob_up:.2f})"
                shares_to_buy = max_shares
                cost = shares_to_buy * current_price
                # Update state (but we will save after decision)
                state["shares"] = shares_to_buy
                state["entry_price"] = current_price
                state["invested"] = cost
                save_state(state)
                shares = state["shares"]
                entry_price = state["entry_price"]
                invested = state["invested"]
                current_value = shares * current_price
                profit_loss = current_value - invested
                profit_pct = (profit_loss / invested * 100) if invested > 0 else 0.0
            else:
                action = "HOLD"
                reason = "Insufficient budget to buy even 1 share"
        else:
            action = "HOLD"
            reason = f"Model predicts down or low confidence (prob_up={prob_up:.2f})"
    else:
        # We have a position – only sell if price > entry price (profit)
        if current_price > entry_price:
            action = "SELL"
            reason = f"Current price (Rs.{current_price:.2f}) > entry price (Rs.{entry_price:.2f}) – profit available"
        else:
            action = "HOLD"
            reason = f"Holding for profit: current (Rs.{current_price:.2f}) ≤ entry (Rs.{entry_price:.2f})"
        # Risk management: compute ATR and suggest stop‑loss / target
        # Skip ATR for now to simplify debugging
        stop_loss_val = None
        target_val = None

    # Display dashboard
    print("\n" + "="*60)
    print(f"Stock: {symbol}")
    print(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("-"*60)
    print(f"Current Price:   Rs.{current_price:,.2f}")
    print(f"Previous Close:  Rs.{prev_close:,.2f}")
    print(f"Daily Change:    {((current_price/prev_close)-1)*100:+.2f}%")
    print("-"*60)
    if shares > 0:
        print(f"Shares Held:     {shares}")
        print(f"Entry Price:     Rs.{entry_price:,.2f}")
        print(f"Invested:        Rs.{invested:,.2f}")
        print(f"Current Value:   Rs.{current_value:,.2f}")
        print(f"P/L:             Rs.{profit_loss:,.2f} ({profit_pct:+.2f}%)")
        if stop_loss_val is not None and target_val is not None:
            print(f"ATR (14):        Rs.{stop_loss_val:.2f}")
            print(f"Suggested Stop‑Loss: Rs.{stop_loss_val:.2f} ({((stop_loss_val/entry_price)-1)*100:+.1f}%)")
            print(f"Suggested Target:   Rs.{target_val:.2f} ({((target_val/entry_price)-1)*100:+.1f}%)")
    else:
        print("Position:        NONE")
        print(f"Available Budget: Rs.{budget:,.2f}")
    print("-"*60)
    print(f"Signal:          {action}")
    if reason:
        print(f"Reason:          {reason}")
    print("="*60 + "\n")
    print("Debug dashboard finished.")

if __name__ == "__main__":
    main()