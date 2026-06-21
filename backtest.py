#!/usr/bin/env python3
"""
Backtest trading AI on historical Indian stock data
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def calculate_rsi(series, period=14):
    """Calculate RSI"""
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def get_signal(row, prev_row=None):
    """
    Generate trading signal based on today's data
    Returns: 'BUY', 'SELL', 'HOLD', strength
    """
    change = row['ChangePercent']
    volume = row['Volume']
    avg_volume = row.get('AvgVolume', volume)  # if not available, use volume

    # Avoid low volume stocks
    if volume < 50000:
        return 'HOLD', 0

    # Strategy 1: Buy on dips (mean reversion)
    if -4 <= change <= -1:
        strength = (abs(change) - 1) * 33.33
        return 'BUY', min(strength, 100)

    # Strategy 2: Buy on strong breakout with volume
    if change > 2 and volume > avg_volume * 1.5:
        strength = min((change - 2) * 20, 100)
        return 'BUY', strength

    # Strategy 3: Sell for profit taking
    if change > 5:
        strength = min((change - 5) * 15, 100)
        return 'SELL', strength

    # Strategy 4: Stop loss - sell if down too much
    if change < -6:
        strength = min((abs(change) - 6) * 20, 100)
        return 'SELL', strength

    return 'HOLD', 0

def backtest_stock(symbol, days=60):
    """
    Backtest a single stock
    Returns: dict with accuracy metrics
    """
    try:
        # Fetch historical data
        ticker = yf.Ticker(symbol)
        # Get enough data for indicators
        hist = ticker.history(period=f"{days+10}d")

        if hist.empty or len(hist) < 20:
            return None

        # Calculate features
        hist = hist.copy()
        hist['ChangePercent'] = (hist['Close'] - hist['Open']) / hist['Open'] * 100
        hist['AvgVolume'] = hist['Volume'].rolling(5).mean()
        hist['NextDayReturn'] = hist['Close'].shift(-1) / hist['Close'] - 1  # next day's return

        # Drop NaN rows
        hist = hist.dropna(subset=['ChangePercent', 'AvgVolume', 'NextDayReturn'])

        if len(hist) < 5:
            return None

        correct = 0
        total = 0
        buy_signals = 0
        sell_signals = 0
        hold_signals = 0

        for idx, row in hist.iterrows():
            signal, strength = get_signal(row)
            next_return = row['NextDayReturn']

            if signal == 'BUY':
                buy_signals += 1
                if next_return > 0:
                    correct += 1
            elif signal == 'SELL':
                sell_signals += 1
                if next_return < 0:
                    correct += 1
            else:  # HOLD
                hold_signals += 1
                # For HOLD, we consider it correct if |next_return| < threshold?
                # Let's not count HOLD in accuracy for simplicity
                continue

            total += 1

        if total == 0:
            accuracy = 0
        else:
            accuracy = correct / total * 100

        return {
            'symbol': symbol,
            'total_signals': total,
            'correct': correct,
            'accuracy': accuracy,
            'buy_signals': buy_signals,
            'sell_signals': sell_signals,
            'hold_signals': hold_signals,
            'avg_return_when_correct': None  # could compute but skip for brevity
        }
    except Exception as e:
        print(f"Error backtesting {symbol}: {e}")
        return None

def main():
    print("Indian Stock Trading AI - Historical Backtest")
    print("=" * 50)

    # List of Indian stocks (NSE) - focus on lower-priced ones
    stocks = [
        "YESBANK.NS", "IDEA.NS", "SUZLON.NS", "RPOWER.NS",
        "PNB.NS", "CANBK.NS", "UNIONBANK.NS", "IDFCFIRSTB.NS",
        "BANKBARODA.NS", "INDIANB.NS", "UCOBANK.NS", "CENTRALBK.NS",
        "BANKINDIA.NS", "MAHABANK.NS",
        "GTLINFRA.NS", "RCOM.NS", "TTML.NS",
        "JPPOWER.NS", "ADANIPOWER.NS", "TATAPOWER.NS",
        "IOC.NS", "SAIL.NS", "HINDPETRO.NS", "BPCL.NS",
        "TATAMOTORS.NS", "MARUTI.NS", "M&M.NS",  # might be >500 but include for test
    ]

    print(f"Backtesting {len(stocks)} stocks over last 60 days...")
    print()

    results = []
    for stock in stocks:
        print(f"Processing {stock}...", end=' ')
        result = backtest_stock(stock, days=60)
        if result:
            results.append(result)
            print(f"Accuracy: {result['accuracy']:.1f}% ({result['correct']}/{result['total_signals']})")
        else:
            print("Failed")

    if not results:
        print("No successful backtests.")
        return

    # Aggregate results
    total_signals = sum(r['total_signals'] for r in results)
    total_correct = sum(r['correct'] for r in results)
    overall_accuracy = total_correct / total_signals * 100 if total_signals > 0 else 0

    print("\n" + "=" * 50)
    print("BACKTEST SUMMARY")
    print("=" * 50)
    print(f"Stocks successfully backtested: {len(results)}/{len(stocks)}")
    print(f"Total trading signals generated: {total_signals}")
    print(f"Correct predictions: {total_correct}")
    print(f"Overall Accuracy: {overall_accuracy:.2f}%")
    print()

    # Per-stock breakdown
    print("Per-Stock Accuracy:")
    print("-" * 50)
    for r in sorted(results, key=lambda x: x['accuracy'], reverse=True):
        print(f"{r['symbol']:<12} {r['accuracy']:>6.2f}% ({r['correct']:>3}/{r['total_signals']:<3}) "
              f"[B:{r['buy_signals']} S:{r['sell_signals']} H:{r['hold_signals']}]")

    # Save results to file
    df = pd.DataFrame(results)
    df.to_csv('backtest_results.csv', index=False)
    print(f"\nDetailed results saved to backtest_results.csv")

    # Interpretation
    print("\n" + "=" * 50)
    print("INTERPRETATION")
    print("=" * 50)
    if overall_accuracy > 60:
        print("✅ Strategy shows promise (>60% accuracy)")
    elif overall_accuracy > 50:
        print("⚠️ Strategy shows slight edge (>50% accuracy)")
    else:
        print("❌ Strategy needs improvement (<50% accuracy)")
    print("\nNote: This is a simplified backtest. Real trading should include:")
    print("- Transaction costs")
    print("- Slippage")
    print("- Position sizing")
    print("- Risk management")
    print("- Out-of-sample testing")

if __name__ == "__main__":
    main()