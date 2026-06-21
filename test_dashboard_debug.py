#!/usr/bin/env python3
"""
Trading Dashboard for a single Indian stock.
- Provides current investment, profit/loss.
- Gives BUY/SELL/HOLD signals with the rule: SELL only when price > entry price (profit).
- Uses an incrementally updated RandomForest model (warm_start) to predict next‑day direction.
- Persists portfolio state and model state.
- Includes daily sentiment (via DuckDuckGo) as a feature.
- Provides ATR‑based stop‑loss and target suggestions when holding a position.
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

# Sentiment analysis imports
try:
    import requests
    from bs4 import BeautifulSoup
    from textblob import TextBlob
    HAS_SENTIMENT = True
except Exception:
    HAS_SENTIMENT = False
    print("Sentiment libraries not installed; sentiment feature will be disabled.")

# Files to persist state
STATE_FILE = 'portfolio.json'
MODEL_FILE = 'model.pkl'
SCALER_FILE = 'scaler.pkl'

def get_news_sentiment(stock_name, date_str):
    """
    Fetch news headlines for a given stock and date using DuckDuckGo HTML scrape.
    Returns average polarity (-1 to 1). If fails, returns 0.
    """
    if not HAS_SENTIMENT:
        return 0.0
    try:
        query = f"{stock_name} stock news {date_str}"
        url = f"https://duckduckgo.com/html/?q={requests.utils.quote(query)}"
        headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'}
        resp = requests.get(url, headers=headers, timeout=8)
        if resp.status_code != 200:
            return 0.0
        soup = BeautifulSoup(resp.text, 'html.parser')
        # Get snippets
        results = soup.find_all('a', class_='result__snippet')
        texts = [r.get_text() for r in results[:5]]
        if not texts:
            texts = [s.get_text() for s in soup.find_all('span', class_='snippet')[:5]]
        if not texts:
            return 0.0
        polarities = []
        for t in texts:
            blob = TextBlob(t)
            polarities.append(blob.sentiment.polarity)
        return float(np.mean(polarities)) if polarities else 0.0
    except Exception:
        return 0.0

# Placeholder for alternative news API (e.g., NewsAPI)
def get_news_sentiment_api(stock_name, date_str, api_key=None):
    """
    Example placeholder for a proper news API (NewsAPI, Bloomberg, etc.).
    Requires an API key. Returns average polarity (-1 to 1) or 0 if not configured.
    """
    if not api_key:
        # No API key provided – fall back to scraped sentiment or zero.
        return get_news_sentiment(stock_name, date_str) if HAS_SENTIMENT else 0.0
    # Implement actual API call here if desired.
    # For now, we just return zero to avoid fake data.
    return 0.0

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
        # Initialize model with warm_start for incremental learning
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
    with open(MODEL_FILE, 'wb') as f:
        pickle.dump(model, f)
    with open(SCALER_FILE, 'wb') as f:
        pickle.dump(scaler, f)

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

def prepare_data(symbol, days=250):
    print(f"[DEBUG] prepare_data: start for {symbol}")
    end = datetime.today()
    start = end - timedelta(days=days+10)  # extra for indicators
    print(f"[DEBUG] Downloading from {start} to {end}")
    df = yf.download(symbol, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    print(f"[DEBUG] Downloaded df shape: {df.shape}")
    # Flatten multi-index columns (e.g., ('Close', 'YESBANK.NS') -> 'Close')
    df.columns = df.columns.get_level_values(0)
    print(f"[DEBUG] After flattening, df columns: {df.columns.tolist()}")
    if df.empty or len(df) < 50:
        print("[DEBUG] df empty or too small")
        return None, None, None
    df = compute_features(df)
    print(f"[DEBUG] After compute_features, df shape: {df.shape}")
    print(f"[DEBUG] After compute_features, df columns: {df.columns.tolist()}")
    # Add date column for sentiment merge
    df['date'] = df.index.date
    unique_dates = df['date'].unique()
    sentiment_map = {}
    # Extract a readable name from symbol (remove .NS)
    base_name = symbol.replace('.NS', '')
    for d in unique_dates:
        date_str = d.strftime('%Y-%m-%d')
        # Use either scraped sentiment or API placeholder; here we prefer scraped.
        sentiment = get_news_sentiment(base_name, date_str) if HAS_SENTIMENT else 0.0
        sentiment_map[date_str] = sentiment
    df['sentiment'] = df['date'].apply(lambda d: sentiment_map.get(d.strftime('%Y-%m-%d'), 0.0))
    df.drop(columns=['date'], inplace=True)
    print(f"[DEBUG] After sentiment, df shape: {df.shape}")
    print(f"[DEBUG] After sentiment, df columns: {df.columns.tolist()}")
    # Target: next day's close > today's close
    print("[DEBUG] Creating target...")
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    print(f"[DEBUG] After target assignment, df shape: {df.shape}")
    print(f"[DEBUG] After target assignment, df columns: {df.columns.tolist()}")
    print(f"[DEBUG] 'target' in df.columns: {'target' in df.columns}")
    # Create training dataset where target is not NaN
    print("[DEBUG] About to dropna...")
    try:
        train_df = df.dropna(subset=['target']).copy()
        print(f"[DEBUG] Success! Train df shape: {train_df.shape}")
    except Exception as e:
        print(f"[DEBUG] Error in dropna: {e}")
        print(f"[DEBUG] df.head(): {df.head()}")
        print(f"[DEBUG] df.dtypes: {df.dtypes}")
        raise
    if train_df.empty:
        print("[DEBUG] train_df empty after dropping NaN")
        return None, None, None
    feature_cols = [c for c in train_df.columns if c not in ['Open','High','Low','Close','Volume','Adj Close','target']]
    print(f"[DEBUG] Feature columns: {feature_cols}")
    X = train_df[feature_cols].values
    y = train_df['target'].values
    print(f"[DEBUG] X shape: {X.shape}, y shape: {y.shape}")
    return X, y, df  # return df with all rows (including today with NaN target)

def main():
    print("=== Indian Stock Trading Dashboard ===")
    # Ask user for symbol and budget
    symbol = "YESBANK.NS"  # input("Enter Indian stock symbol (e.g., YESBANK.NS): ").strip().upper()
    if not symbol.endswith('.NS'):
        symbol = symbol + '.NS'
    budget = 500.0  # float(input("Enter total budget for this stock (INR, default 500): ") or 500)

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
    # Drop NaN closes (e.g., if latest bar not yet available)
    close_series = hist['Close'].dropna()
    if close_series.empty:
        print("Error: No valid close prices found for", symbol)
        return
    current_price = close_series.iloc[-1]
    prev_close = close_series.iloc[-2] if len(close_series) > 1 else current_price

    # Prepare data and update model incrementally
    data = prepare_data(symbol, days=250)
    if data is None:
        print("Error: Insufficient data for modeling.")
        return
    X, y, df_full = data

    # Load or create model & scaler
    model, scaler = load_model()
    # Fit scaler on all data (could also update incrementally, but refitting is fine)
    X_scaled = scaler.fit_transform(X)
    # Incremental learning via warm_start: increase n_estimators slightly each run to add trees
    # Ensure we don't exceed a reasonable limit
    max_estimators = 1000
    if model.n_estimators < max_estimators:
        model.n_estimators += 50  # add 50 trees each run
    model.fit(X_scaled, y)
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
        atr_series = compute_atr(df_full, period=14)
        if not atr_series.empty:
            atr_val = atr_series.iloc[-1]
            if not np.isnan(atr_val):
                sl_multiplier = 1.0
                tp_multiplier = 2.0  # 2:1 reward/risk
                stop_loss = entry_price - sl_multiplier * atr_val
                target_price = entry_price + tp_multiplier * atr_val
                # Store for display
                stop_loss_val = stop_loss
                target_val = target_price
            else:
                stop_loss_val = None
                target_val = None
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

def compute_atr(df, period=14):
    """Average True Range over `period`."""
    high = df['High']
    low = df['Low']
    close = df['Close']
    tr1 = high - low
    tr2 = abs(high - close.shift())
    tr3 = abs(low - close.shift())
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()
    return atr

if __name__ == "__main__":
    main()