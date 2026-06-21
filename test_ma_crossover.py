#!/usr/bin/env python3
"""
Test moving average crossover rule for predicting next-day direction.
"""
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def backtest_ma_crossover(symbol, start_date, end_date, short_window=5, long_window=20):
    df_full = yf.download(symbol, start=start_date.strftime('%Y-%m-%d'), end=end_date.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_full.empty:
        return 0.0, 0
    df_full.columns = df_full.columns.get_level_values(0)
    df_full['ma_short'] = df_full['Close'].rolling(short_window).mean()
    df_full['ma_long'] = df_full['Close'].rolling(long_window).mean()
    df_full['target'] = (df_full['Close'].shift(-1) > df_full['Close']).astype(int)

    predictions = []
    actuals = []

    for i in range(len(df_full)):
        ma_short = df_full['ma_short'].iloc[i]
        ma_long = df_full['ma_long'].iloc[i]
        if pd.isna(ma_short) or pd.isna(ma_long):
            continue
        if ma_short > ma_long:
            pred = 1  # predict up
        else:
            pred = 0  # predict down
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

    print(f"Testing MA crossover for {symbol} from {start_date.date()} to {end_date.date()}")
    print("Short window / Long window -> Accuracy (%) over N signals")

    # Try different window combinations
    for short in [5, 10, 15]:
        for long in [20, 30, 40]:
            if short >= long:
                continue
            acc, n_signals = backtest_ma_crossover(symbol, start_date, end_date, short_window=short, long_window=long)
            print(f"{short:2d}/{long:2d} -> {acc*100:6.2f}% over {n_signals:3d} signals")
            if acc >= 0.80 and n_signals >= 10:
                print(f"  ==> Accuracy >= 80% achieved with at least 10 signals! Stopping.")
                break
        else:
            continue
        break