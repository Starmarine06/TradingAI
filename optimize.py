#!/usr/bin/env python3
"""
Parameter optimization and walk-forward backtest for Indian Stock Trading AI
"""

import yfinance as yf
import pandas as pd
import numpy as np
from itertools import product
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import warnings
warnings.filterwarnings('ignore')

def compute_indicators(df):
    """Calculate technical indicators"""
    df = df.copy()
    # Ensure required columns
    df['return'] = df['Close'].pct_change()
    # SMA
    df['sma5'] = df['Close'].rolling(5).mean()
    df['sma10'] = df['Close'].rolling(10).mean()
    # RSI (14)
    delta = df['Close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    rs = gain / loss
    df['rsi'] = 100 - (100 / (1 + rs))
    # MACD
    ema12 = df['Close'].ewm(span=12, adjust=False).mean()
    ema26 = df['Close'].ewm(span=26, adjust=False).mean()
    df['macd'] = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist'] = df['macd'] - df['macd_signal']
    # Bollinger Bands (20, 2)
    df['bb_mid'] = df['Close'].rolling(20).mean()
    bb_std = df['Close'].rolling(20).std()
    df['bb_upper'] = df['bb_mid'] + 2 * bb_std
    df['bb_lower'] = df['bb_mid'] - 2 * bb_std
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / df['bb_mid']
    # Volatility (5-day std of returns)
    df['volatility'] = df['return'].rolling(5).std()
    # Volume avg
    df['vol_avg5'] = df['Volume'].rolling(5).mean()
    return df

def generate_signal(row, params):
    """
    Generate signal based on parameters
    params: dict with keys:
        sma5_thresh_buy: e.g., 0.01 means price > sma5 * 1.01
        sma5_thresh_sell: e.g., -0.01 means price < sma5 * 0.99
        rsi_buy: RSI below this -> buy signal component
        rsi_sell: RSI above this -> sell signal component
        vol_mult: volume > vol_mult * vol_avg5 needed for buy
        macd_pos: macd > macd_signal * (1 + macd_pos) for buy
    Returns: 'BUY', 'SELL', 'HOLD'
    """
    # Default to HOLD
    signal = 'HOLD'
    # Conditions for BUY
    buy_cond = []
    if params.get('use_sma5_buy', False):
        buy_cond.append(row['Close'] > row['sma5'] * (1 + params['sma5_thresh_buy']))
    if params.get('use_rsi_buy', False):
        buy_cond.append(row['rsi'] < params['rsi_buy'])
    if params.get('use_vol_buy', False):
        buy_cond.append(row['Volume'] > params['vol_mult'] * row['vol_avg5'])
    if params.get('use_macd_buy', False):
        buy_cond.append(row['macd'] > row['macd_signal'] * (1 + params['macd_pos']))
    # Conditions for SELL
    sell_cond = []
    if params.get('use_sma5_sell', False):
        sell_cond.append(row['Close'] < row['sma5'] * (1 + params['sma5_thresh_sell']))  # note thresh_sell likely negative
    if params.get('use_rsi_sell', False):
        sell_cond.append(row['rsi'] > params['rsi_sell'])
    if params.get('use_macd_sell', False):
        sell_cond.append(row['macd'] < row['macd_signal'] * (1 + params['macd_neg']))
    # Require all conditions? We'll use AND for buy, AND for sell.
    if params.get('logic_and', True):
        buy = all(buy_cond) if buy_cond else False
        sell = all(sell_cond) if sell_cond else False
    else:
        buy = any(buy_cond) if buy_cond else False
        sell = any(sell_cond) if sell_cond else False
    if buy:
        signal = 'BUY'
    elif sell:
        signal = 'SELL'
    return signal

def backtest_stock(params, symbol, start_date, end_date):
    """Run backtest for a stock within date range, return accuracy"""
    try:
        # Fetch data
        ticker = yf.Ticker(symbol)
        # Fetch a bit more to have enough history for indicators
        hist = ticker.history(start=start_date, end=end_date)
        if hist.empty or len(hist) < 30:
            return None, None
        hist = compute_indicators(hist)
        # Drop rows with NaN indicators
        hist = hist.dropna()
        if hist.empty:
            return None, None
        # Create label: next day's close > today's close?
        hist['next_close'] = hist['Close'].shift(-1)
        hist['label'] = (hist['next_close'] > hist['Close']).astype(int)  # 1 = up, 0 = down/equal
        hist = hist.dropna(subset=['label'])
        if hist.empty:
            return None, None
        # Generate signals
        hist['signal'] = hist.apply(lambda row: generate_signal(row, params), axis=1)
        # Map signal to prediction: BUY -> predict up (1), SELL -> predict down (0), HOLD -> we skip?
        # For accuracy we consider only BUY/SELL vs HOLD? We'll treat HOLD as no prediction (skip).
        pred_map = {'BUY': 1, 'SELL': 0, 'HOLD': None}
        hist['pred'] = hist['signal'].map(pred_map)
        # Drop HOLD rows for accuracy calculation
        df_test = hist[hist['pred'].notnull()].copy()
        if df_test.empty:
            return None, None
        acc = accuracy_score(df_test['label'], df_test['pred'])
        return acc, len(df_test)
    except Exception as e:
        return None, None

def parameter_search(symbols, train_start, train_end):
    """Grid search over simple parameter set"""
    # Define parameter grid (small for speed)
    param_grid = {
        'sma5_thresh_buy': [0.0, 0.005, 0.01],  # price > sma5 * (1+thresh)
        'sma5_thresh_sell': [-0.01, -0.005, 0.0], # price < sma5 * (1+thresh) (thresh negative or zero)
        'rsi_buy': [30, 35, 40],
        'rsi_sell': [60, 65, 70],
        'vol_mult': [1.0, 1.5, 2.0],
        'macd_pos': [0.0, 0.01],
        'macd_neg': [0.0, -0.01],
        'use_sma5_buy': [True],
        'use_sma5_sell': [True],
        'use_rsi_buy': [True],
        'use_rsi_sell': [True],
        'use_vol_buy': [True],
        'use_macd_buy': [False],  # disable for simplicity
        'use_macd_sell': [False],
        'logic_and': [True]
    }
    keys = list(param_grid.keys())
    values = list(param_grid.values())
    best_acc = -1
    best_params = None
    best_count = 0
    total_combos = np.prod([len(v) for v in values])
    count = 0
    for combo in product(*values):
        count += 1
        params = dict(zip(keys, combo))
        # Evaluate across symbols
        accs = []
        lens = []
        for sym in symbols:
            acc, n = backtest_stock(params, sym, train_start, train_end)
            if acc is not None:
                accs.append(acc)
                lens.append(n)
        if not accs:
            continue
        # Weighted average by number of samples
        weighted_acc = np.average(accs, weights=lens) if lens else np.mean(accs)
        if weighted_acc > best_acc:
            best_acc = weighted_acc
            best_params = params.copy()
            best_count = int(np.sum(lens)) if lens else 0
        if count % 50 == 0:
            print(f"  Processed {count}/{total_combos} combos, best acc so far: {best_acc:.4f}")
    return best_params, best_acc, best_count

def walk_forward(symbols, data_start, data_end, train_window_days=30, test_window_days=10):
    """Walk-forward: rolling window"""
    # Convert to datetime
    start_dt = pd.to_datetime(data_start)
    end_dt = pd.to_datetime(data_end)
    # We'll step by test_window_days
    results = []
    current_start = start_dt
    while current_start + pd.Timedelta(days=train_window_days + test_window_days) <= end_dt:
        train_start = current_start
        train_end = current_start + pd.Timedelta(days=train_window_days)
        test_start = train_end
        test_end = train_end + pd.Timedelta(days=test_window_days)
        # Format dates as strings yyyy-mm-dd
        ts = train_start.strftime('%Y-%m-%d')
        te = train_end.strftime('%Y-%m-%d')
        print(f"\nWindow: train {ts} to {te}, test {test_start.strftime('%Y-%m-%d')} to {test_end.strftime('%Y-%m-%d')}")
        # Find best params on training data
        best_params, train_acc, train_n = parameter_search(symbols, ts, te)
        if best_params is None:
            print("  No valid params found, skipping window.")
            current_start = test_start
            continue
        # Evaluate on test data
        test_accs = []
        test_lens = []
        for sym in symbols:
            acc, n = backtest_stock(best_params, sym, test_start.strftime('%Y-%m-%d'), test_end.strftime('%Y-%m-%d'))
            if acc is not None:
                test_accs.append(acc)
                test_lens.append(n)
        if test_accs:
            weighted_test_acc = np.average(test_accs, weights=test_lens) if test_lens else np.mean(test_accs)
            results.append({
                'train_start': ts,
                'train_end': te,
                'test_start': test_start.strftime('%Y-%m-%d'),
                'test_end': test_end.strftime('%Y-%m-%d'),
                'train_acc': train_acc,
                'test_acc': weighted_test_acc,
                'params': best_params
            })
            print(f"  Train Accuracy: {train_acc:.4f} (n={train_n})")
            print(f"  Test Accuracy:  {weighted_test_acc:.4f}")
        else:
            print("  No test signals.")
        current_start = test_start
    return results

def main():
    print("Indian Stock Trading AI - Parameter Optimization & Walk-Forward")
    print("=" * 60)
    # Define a subset of stocks for speed (lower-priced, liquid)
    symbols = [
        "YESBANK.NS", "IDEA.NS", "SUZLON.NS", "RPOWER.NS",
        "PNB.NS", "CANBK.NS", "UNIONBANK.NS", "IDFCFIRSTB.NS",
        "BANKBARODA.NS", "INDIANB.NS", "UCOBANK.NS", "CENTRALBK.NS",
        "GTLINFRA.NS", "RCOM.NS", "TTML.NS", "JPPOWER.NS"
    ]
    # Use last ~4 months of data (~120 trading days)
    end_date = pd.Timestamp.today()
    start_date = end_date - pd.Timedelta(days=180)  # approx 6 months calendar to ensure enough trading days
    print(f"Stocks: {len(symbols)}")
    print(f"Date range: {start_date.date()} to {end_date.date()}")
    # Run walk-forward
    print("\nStarting walk-forward analysis...")
    wf_results = walk_forward(symbols,
                              start_date.strftime('%Y-%m-%d'),
                              end_date.strftime('%Y-%m-%d'),
                              train_window_days=30,
                              test_window_days=10)
    # Summarize
    if wf_results:
        print("\n" + "=" * 60)
        print("WALK-FORWARD SUMMARY")
        print("=" * 60)
        for i, r in enumerate(wf_results, 1):
            print(f"Fold {i}:")
            print(f"  Train: {r['train_start']} to {r['train_end']} -> Acc: {r['train_acc']:.4f}")
            print(f"  Test:  {r['test_start']} to {r['test_end']} -> Acc: {r['test_acc']:.4f}")
            # Show a few key params
            p = r['params']
            print(f"  Params: sma5_buy={p.get('sma5_thresh_buy')}, sma5_sell={p.get('sma5_thresh_sell')}, "
                  f"rsi_buy={p.get('rsi_buy')}, rsi_sell={p.get('rsi_sell')}, vol_mult={p.get('vol_mult')}")
        avg_test_acc = np.mean([r['test_acc'] for r in wf_results])
        print(f"\nAverage Test Accuracy across {len(wf_results)} folds: {avg_test_acc:.4f}")
        # Save results
        import json
        with open('wf_results.json', 'w') as f:
            json.dump(wf_results, f, indent=2, default=str)
        print("Detailed results saved to wf_results.json")
    else:
        print("No walk-forward results generated.")

if __name__ == "__main__":
    main()