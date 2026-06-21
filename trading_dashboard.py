#!/usr/bin/env python3
"""
Trading Dashboard for a single Indian stock.
- Provides current investment, profit/loss.
- Gives BUY/SELL/HOLD signals with the rule: SELL only when price > entry price (profit).
- Retrains a Logistic Regression model on the latest 150 trading days of data (ensuring it learns as it goes).
- Uses professional trader indicators (EMA 9/21, SMA 50/200, RSI, MACD, Bollinger Bands, ATR, Stochastics, ADX, Volume).
- Persists portfolio state and model state.
- Suggested stop-loss and targets based on ATR.
"""

import yfinance as yf
import pandas as pd
import numpy as np
import json
import os
import pickle
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

# Files to persist state
STATE_FILE = 'portfolio.json'
MODEL_FILE = 'model.pkl'
SCALER_FILE = 'scaler.pkl'

def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE, 'r') as f:
            return json.load(f)
    return {"symbol": None, "shares": 0, "entry_price": 0.0, "invested": 0.0}

def save_state(state):
    with open(STATE_FILE, 'w') as f:
        json.dump(state, f, indent=2)

def load_model():
    """Load persisted model and scaler, or initialize new ones."""
    if os.path.exists(MODEL_FILE) and os.path.exists(SCALER_FILE):
        with open(MODEL_FILE, 'rb') as f:
            model = pickle.load(f)
        with open(SCALER_FILE, 'rb') as f:
            scaler = pickle.load(f)
        return model, scaler
    else:
        model = LogisticRegression(max_iter=1000, random_state=42)
        scaler = StandardScaler()
        return model, scaler

def save_model(model, scaler):
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)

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

def prepare_data(symbol, calendar_days=500, lookback_training=150):
    print(f"[DEBUG] prepare_data: start for {symbol}, calendar_days={calendar_days}")
    end = datetime.today()
    start = end - timedelta(days=calendar_days)
    df = yf.download(symbol, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df.empty or len(df) < 220:
        print(f"[DEBUG] df too small: {len(df)} rows")
        return None, None, None
    df.columns = df.columns.get_level_values(0)
    df = compute_trader_indicators(df)
    
    # Target: next day's close > today's close
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    
    # We want to train on the latest `lookback_training` days
    # Drop rows with NaN in features or target for training
    feature_cols = [c for c in df.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
    train_df = df.dropna(subset=feature_cols + ['target']).copy()
    
    if len(train_df) < lookback_training:
        print(f"[DEBUG] train_df too small ({len(train_df)} rows) for training lookback of {lookback_training} days")
        return None, None, None
        
    # Take the latest lookback_training rows for training
    train_df = train_df.iloc[-lookback_training:]
    
    X = train_df[feature_cols].values
    y = train_df['target'].values
    print(f"[DEBUG] Training X shape: {X.shape}, y shape: {y.shape}")
    return X, y, df

def main():
    print("[DEBUG] main: start")
    print("=== Indian Stock Trading Dashboard ===")
    symbol = input("Enter Indian stock symbol (e.g., KOTAKBANK.NS): ").strip().upper()
    if not symbol.endswith('.NS'):
        symbol = symbol + '.NS'
    try:
        budget = float(input("Enter total budget for this stock (INR, default 500): ") or 500)
    except:
        budget = 500.0
    print(f"[DEBUG] main: symbol={symbol}, budget={budget}")

    state = load_state()
    # If symbol changed, reset state
    if state.get("symbol") != symbol:
        state = {"symbol": symbol, "shares": 0, "entry_price": 0.0, "invested": 0.0}
        save_state(state)

    # Fetch latest price
    ticker = yf.Ticker(symbol)
    hist = ticker.history(period='2d')
    if hist.empty:
        print("Error: Could not fetch data for", symbol)
        return
    close_series = hist['Close'].dropna()
    if close_series.empty:
        print("Error: No valid close prices found for", symbol)
        return
    current_price = close_series.iloc[-1]
    prev_close = close_series.iloc[-2] if len(close_series) > 1 else current_price

    # Prepare data and update model incrementally
    # Download 600 calendar days to have enough warm-up for SMA 200 and 150 days of lookback training
    X, y, df_full = prepare_data(symbol, calendar_days=600, lookback_training=150)
    if X is None:
        print("Error: Insufficient data for modeling.")
        return

    # Load or create model & scaler
    model, scaler = load_model()
    # Fit scaler on all data
    X_scaled = scaler.fit_transform(X)
    model.fit(X_scaled, y)
    print(f"[DEBUG] Model n_features_in_: {getattr(model, 'n_features_in_', 'not available')}")
    # Save updated model and scaler
    save_model(model, scaler)

    # Predict today using the last row
    feature_cols = [c for c in df_full.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
    X_last = df_full[feature_cols].iloc[-1:].values
    X_last_scaled = scaler.transform(X_last)
    pred = model.predict(X_last_scaled)[0]
    prob = model.predict_proba(X_last_scaled)[0]
    prob_up = prob[1]  # probability of upward move

    # Determine action
    action = "HOLD"
    reason = ""
    shares = state["shares"]
    entry_price = state["entry_price"]
    invested = state["invested"]
    current_value = shares * current_price
    profit_loss = current_value - invested if shares > 0 else 0.0
    profit_pct = (profit_loss / invested * 100) if invested > 0 else 0.0

    # 15+ years experience trading rules:
    # Buy threshold is 0.65 (high confidence bullish move)
    # Sell threshold is 0.35 (high confidence bearish move)
    CONFIDENCE_BUY = 0.65
    CONFIDENCE_SELL = 0.35

    if shares == 0:
        # No position – consider buying if model predicts up and confidence > threshold
        if prob_up > CONFIDENCE_BUY:
            # Calculate how many shares we can buy with budget
            max_shares = int(budget // current_price)
            if max_shares > 0:
                action = "BUY"
                reason = f"Model predicts upward move with high confidence (prob={prob_up:.2f})"
                shares_to_buy = max_shares
                cost = shares_to_buy * current_price
                # Update state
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
        # We hold a position – only sell if we are in profit (current price > entry price)
        # AND the model predicts a downward move (prob_up < 0.35)
        if current_price > entry_price:
            if prob_up < CONFIDENCE_SELL:
                action = "SELL"
                reason = f"Taking profit: Current price (Rs.{current_price:.2f}) > entry (Rs.{entry_price:.2f}) AND model predicts downward move (prob_up={prob_up:.2f})"
                # Reset state after selling
                state = {"symbol": symbol, "shares": 0, "entry_price": 0.0, "invested": 0.0}
                save_state(state)
            else:
                action = "HOLD"
                reason = f"Riding the trend: Current price (Rs.{current_price:.2f}) > entry (Rs.{entry_price:.2f}) but model suggests upward momentum (prob_up={prob_up:.2f})"
        else:
            action = "HOLD"
            reason = f"Holding for profit: current (Rs.{current_price:.2f}) ≤ entry (Rs.{entry_price:.2f}) (Never sell at a loss)"

        # Risk management: suggest stop‑loss / target based on ATR
        atr_val = df_full['atr_14'].iloc[-1] if 'atr_14' in df_full.columns else None
        if atr_val and not np.isnan(atr_val):
            sl_multiplier = 1.0
            tp_multiplier = 2.0  # 2:1 reward/risk ratio
            stop_loss_val = entry_price - sl_multiplier * atr_val
            target_val = entry_price + tp_multiplier * atr_val
        else:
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
            print(f"ATR (14):        Rs.{atr_val:.4f}")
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

if __name__ == "__main__":
    main()