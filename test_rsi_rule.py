#!/usr/bin/env python3
"""
Test simple RSI rule for predicting next-day direction.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def compute_rsi(df, period=14):
    df = df.copy()
    delta = df['Close'].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    ma_up = up.rolling(period).mean()
    ma_down = down.rolling(period).mean()
    rs = ma_up / ma_down
    rs = rs.replace([np.inf, -np.inf], np.nan)
    df['rsi'] = 100 - (100 / (1 + rs))
    return df

def backtest_rsi_rule(symbol, start_date, end_date, rsi_period=14, oversold=30, overbought=70):
    df_full = yf.download(symbol, start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_full.empty:
        return 0.0, 0
    df_full.columns = df_full.columns.get_level_values(0)
    df_full = compute_rsi(df_full, rsi_period)
    df_full['target'] = (df_full['Close'].shift(-1) > df_full['Close']).astype(int)

    predictions = []
    actuals = []

    # We need at least one day of data to compute RSI, but we'll start from index 0
    for i in range(len(df_full)):
        rsi = df_full['rsi'].iloc[i]
        if pd.isna(rsi):
            continue
        if rsi < oversold:
            pred = 1  # predict up
        elif rsi > overbought:
            pred = 0  # predict down
        else:
            continue  # no signal
        actual = df_full['target'].iloc[i]
        predictions.append(pred)
        actuals.append(actual)

    if len(predictions) == 0:
        return 0.0, 0
    accuracy = np.mean(np.array(predictions) == np.array(actuals))
    return accuracy, len(predictions)

if __name__ == "__main__":
    symbol = "YESBANK.NS"
    end_date = datetime.today()
    start_date = end_date - timedelta(days=60)  # last 60 days for backtest

    print(f"Testing RSI rule for {symbol} from {start_date.date()} to {end_date.date()}")
    print("RSI period -> Oversold/Overbought -> Accuracy (%) over N signals")

    # Try different RSI periods and thresholds
    for period in [14]:
        for ob in [70, 75, 80]:
            os = 100 - ob  # symmetric
            acc, n_signals = backtest_rsi_rule(symbol, start_date, end_date, rsi_period=period, oversold=os, overbought=ob)
            print(f"{period:2d} period -> OS{os:2d}/OB{ob:2d} -> {acc*100:6.2f}% over {n_signals:3d} signals")
            if acc >= 0.80 and n_signals >= 10:
                print(f"  ==> Accuracy >= 80% achieved with at least 10 signals! Stopping.")
                break
        else:
            continue
        break