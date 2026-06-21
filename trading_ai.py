#!/usr/bin/env python3
"""
Trading AI for Indian Stocks
Budget: 500 INR
Goal: Generate profit by end of day
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime
import sys

def get_indian_stock_data(symbols, period="1d"):
    """
    Fetch data for Indian stocks
    Symbols should be in format: STOCKNAME.NS for NSE or STOCKNAME.BO for BSE
    """
    data = {}
    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period)
            if not hist.empty and len(hist) > 0:
                data[symbol] = {
                    'current_price': float(hist['Close'].iloc[-1]),
                    'open': float(hist['Open'].iloc[-1]),
                    'high': float(hist['High'].iloc[-1]),
                    'low': float(hist['Low'].iloc[-1]),
                    'volume': int(hist['Volume'].iloc[-1]) if not pd.isna(hist['Volume'].iloc[-1]) else 0,
                    'change_percent': float(((hist['Close'].iloc[-1] - hist['Open'].iloc[-1]) / hist['Open'].iloc[-1]) * 100)
                }
            else:
                data[symbol] = None
        except Exception as e:
            # Silently skip invalid symbols
            data[symbol] = None
    return data

def find_affordable_stocks(max_price=500):
    """
    Find Indian stocks under max_price INR
    """
    # List of some common Indian stocks (NSE) - focusing on known active ones
    indian_stocks = [
        # Banking & Finance (often lower priced)
        "YESBANK.NS",       # Yes Bank
        "IDEA.NS",          # Vodafone Idea
        "SUZLON.NS",        # Suzlon Energy
        "RPOWER.NS",        # Reliance Power
        "PNB.NS",           # Punjab National Bank
        "CANBK.NS",         # Canara Bank
        "UNIONBANK.NS",     # Union Bank
        "IDFCFIRSTB.NS",    # IDFC First Bank
        "BANKBARODA.NS",    # Bank of Baroda
        "INDIANB.NS",       # Indian Bank
        "UCOBANK.NS",       # UCO Bank
        "CENTRALBK.NS",     # Central Bank of India
        "BANKINDIA.NS",     # Bank of India
        "MAHABANK.NS",      # Bank of Maharashtra

        # Telecom
        "GTLINFRA.NS",      # GTL Infrastructure
        "RCOM.NS",          # Reliance Communications

        # Energy & Power
        "JPPOWER.NS",       # Jaiprakash Power Ventures
        "ADANIPOWER.NS",    # Adani Power
        "TATAPOWER.NS",     # Tata Power
        "POWERGRID.NS",     # Power Grid Corporation
        "NTPC.NS",          # NTPC Limited

        # Others
        "IOC.NS",           # Indian Oil Corporation
        "SAIL.NS",          # Steel Authority of India
        "HINDPETRO.NS",     # Hindustan Petroleum
        "BPCL.NS",          # Bharat Petroleum
        "ONGC.NS",          # Oil and Natural Gas Corporation
        "COALINDIA.NS",     # Coal India
        "TATAMOTORS.NS",    # Tata Motors
        "MARUTI.NS",        # Maruti Suzuki
        "M&M.NS",           # Mahindra & Mahindra
        "TATASTEEL.NS",     # Tata Steel
        "JSWSTEEL.NS",      # JSW Steel
        "HINDALCO.NS",      # Hindalco Industries
        "VEDL.NS",          # Vedanta Limited
    ]

    print(f"Fetching data for {len(indian_stocks)} Indian stocks...")
    stock_data = get_indian_stock_data(indian_stocks)

    affordable_stocks = []
    for symbol, data in stock_data.items():
        if data and data['current_price'] > 0 and data['current_price'] <= max_price:
            affordable_stocks.append({
                'symbol': symbol,
                'price': data['current_price'],
                'change_percent': data['change_percent'],
                'volume': data['volume']
            })

    # Sort by price (ascending) to buy more shares with limited budget
    affordable_stocks.sort(key=lambda x: x['price'])

    return affordable_stocks

def calculate_shares_to_buy(price, budget):
    """
    Calculate number of shares to buy given price and budget
    """
    if price <= 0:
        return 0
    shares = int(budget // price)
    return max(shares, 1) if shares > 0 else 0

def simple_trading_strategy(stock_data):
    """
    Improved trading strategy for small budget day trading
    """
    change = stock_data['change_percent']
    volume = stock_data['volume']

    # Get average volume if we had historical data (simplified)
    # For now, just use volume as indicator of interest

    # Avoid stocks with extremely low volume (might be illiquid)
    if volume < 50000:  # Less than 50k shares traded (adjustable)
        return "HOLD", 0

    # Strategy 1: Buy on dips (mean reversion)
    # If stock is down 1-4% today, might bounce back
    if -4 <= change <= -1:
        strength = (abs(change) - 1) * 33.33  # Scale 1-4% to 0-100 strength
        return "BUY", min(strength, 100)

    # Strategy 2: Buy on strong breakout with volume
    # If stock is up >2% with high volume, momentum might continue
    if change > 2 and volume > 100000:  # Up more than 2% with decent volume
        strength = min((change - 2) * 20, 100)  # Scale 2%+ to strength
        return "BUY", strength

    # Strategy 3: Sell for profit taking
    # If stock is up >5%, consider taking profit
    if change > 5:
        strength = min((change - 5) * 15, 100)  # Scale 5%+ to strength
        return "SELL", strength

    # Strategy 4: Stop loss - sell if down too much
    if change < -6:  # Down more than 6%, cut losses
        strength = min((abs(change) - 6) * 20, 100)
        return "SELL", strength

    # Default: hold
    return "HOLD", 0

def main():
    print("=" * 50)
    print("Indian Stock Trading AI")
    print("Budget: 500 INR")
    print("=" * 50)

    # Find affordable stocks
    affordable_stocks = find_affordable_stocks(max_price=500)

    if not affordable_stocks:
        print("No affordable stocks found under 500 INR")
        return

    print(f"\nFound {len(affordable_stocks)} affordable stocks:")
    print("-" * 60)
    for i, stock in enumerate(affordable_stocks[:15]):  # Show top 15
        print(f"{i+1:>2}. {stock['symbol']:<12} Rs.{stock['price']:>7.2f} "
              f"({stock['change_percent']:>+6.2f}%) Vol: {stock['volume']:>8,.0f}")

    # Select top 5 stocks for trading (diversify across low-priced stocks)
    selected_stocks = affordable_stocks[:5]

    print("\n" + "=" * 50)
    print("Selected Stocks for Trading:")
    print("=" * 50)

    total_investment = 0
    trades = []
    budget_per_stock = 500 // len(selected_stocks) if selected_stocks else 0

    for stock in selected_stocks:
        symbol = stock['symbol']
        price = stock['price']

        # Get more detailed data for decision making
        detailed_data = get_indian_stock_data([symbol], period="2d")
        if symbol in detailed_data and detailed_data[symbol]:
            data = detailed_data[symbol]
            action, strength = simple_trading_strategy(data)

            # Calculate shares we can buy
            shares = calculate_shares_to_buy(price, budget_per_stock)
            investment = shares * price

            if action == "BUY" and shares > 0:
                trades.append({
                    'symbol': symbol,
                    'action': action,
                    'shares': shares,
                    'price': price,
                    'investment': investment,
                    'reason': f"Price down {data['change_percent']:.2f}% (oversold)",
                    'strength': strength
                })
                total_investment += investment
                print(f"BUY  {symbol:<12} {shares:>4} shares @ Rs.{price:>6.2f} = Rs.{investment:>6.2f} "
                      f"[{data['change_percent']:>+6.2f}%]")
            elif action == "SELL":
                print(f"SELL {symbol:<12} (not holding) @ Rs.{price:>6.2f} "
                      f"[{data['change_percent']:>+6.2f}%]")
            else:
                print(f"HOLD {symbol:<12} @ Rs.{price:>6.2f} "
                      f"[{data['change_percent']:>+6.2f}%]")

    print("-" * 50)
    print(f"Total Planned Investment: Rs.{total_investment:.2f}")
    print(f"Remaining Budget: Rs.{500 - total_investment:.2f}")

    if trades:
        print("\n" + "=" * 50)
        print("Trading Signals Generated:")
        print("=" * 50)
        for trade in trades:
            print(f"{trade['action']} {trade['symbol']}: {trade['shares']} shares "
                  f"@ Rs.{trade['price']:.2f} (Rs.{trade['investment']:.2f})")
            print(f"  Reason: {trade['reason']}")

    # Save trading plan to file
    save_trading_plan(trades, total_investment)

    return trades

def save_trading_plan(trades, total_investment):
    """
    Save trading plan to a file for reference
    """
    try:
        with open('trading_plan.txt', 'w', encoding='utf-8') as f:
            f.write(f"Indian Stock Trading Plan\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Budget: 500 INR\n")
            f.write(f"Total Investment: Rs.{total_investment:.2f}\n")
            f.write(f"Remaining: Rs.{500 - total_investment:.2f}\n")
            f.write("-" * 50 + "\n")
            for trade in trades:
                f.write(f"{trade['action']} {trade['symbol']} {trade['shares']} shares "
                       f"@ Rs.{trade['price']:.2f} = Rs.{trade['investment']:.2f}\n")
                f.write(f"  Reason: {trade['reason']}\n\n")
        print(f"\nTrading plan saved to trading_plan.txt")
    except Exception as e:
        print(f"Warning: Could not save trading plan: {e}")

if __name__ == "__main__":
    try:
        trades = main()
        if trades:
            print(f"\nGenerated {len(trades)} trading signals.")
        else:
            print("\nNo trading signals generated (all HOLD).")
    except Exception as e:
        print(f"Error running trading AI: {e}")
        import traceback
        traceback.print_exc()