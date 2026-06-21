#!/usr/bin/env python3
import yfinance as yf
import pandas as pd
import numpy as np

def compute_indicators(df):
    df = df.copy()
    df['return'] = df['Close'].pct_change()
    df['sma5'] = df['Close'].rolling(5).mean()
    df['rsi'] = 100 - (100 / (1 + (df['Close'].diff().where(lambda x: x>0,0).rolling(14).mean() / (-df['Close'].diff().where(lambda x: x<0,0).rolling(14).mean()).replace([np.inf,-np.inf], np.nan))))
    return df

def generate_signal(row, params):
    if row['Close'] > row['sma5'] * (1 + params['sma_thresh']) and row['rsi'] < params['rsi_buy']:
        return 'BUY'
    elif row['Close'] < row['sma5'] * (1 + params['sma_thresh_sell']) and row['rsi'] > params['rsi_sell']:
        return 'SELL'
    else:
        return 'HOLD'

def backtest(params, symbol, start, end):
    try:
        df = yf.download(symbol, start=start, end=end, progress=False)
        if df.empty or len(df) < 20:
            return None
        df = compute_indicators(df)
        df = df.dropna()
        if df.empty:
            return None
        df['signal'] = df.apply(lambda r: generate_signal(r, params), axis=1)
        df['next_up'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        df = df.dropna(subset=['next_up'])
        df['pred'] = df['signal'].map({'BUY':1, 'SELL':0, 'HOLD':np.nan})
        df = df.dropna(subset=['pred'])
        if df.empty:
            return None
        from sklearn.metrics import accuracy_score
        acc = accuracy_score(df['next_up'], df['pred'])
        return acc, len(df)
    except Exception as e:
        return None

symbols = ["YESBANK.NS", "IDEA.NS"]
best = -1
bestp = None
for s_th in [0, 0.005]:
    for s_th_s in [-0.005, 0]:
        for rsi_b in [30, 35]:
            for rsi_s in [60, 65]:
                params = {'sma_thresh': s_th, 'sma_thresh_sell': s_th_s, 'rsi_buy': rsi_b, 'rsi_sell': rsi_s}
                accs = []
                for sym in symbols:
                    res = backtest(params, sym, "2026-04-01", "2026-06-01")
                    if res:
                        accs.append(res[0])
                if accs:
                    avg = np.mean(accs)
                    if avg > best:
                        best = avg
                        bestp = params
print(f"Best accuracy: {best:.4f} with params {bestp}")