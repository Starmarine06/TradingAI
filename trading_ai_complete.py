#!/usr/bin/env python3
"""
Complete Trading AI for Indian Stocks
Budget: 500 INR
Goal: Generate profit by end of day (or next day)
Includes: Entry signals, stop loss, targets, position sizing
"""

import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import sys

def get_indian_stock_data(symbols, period="5d", interval="1d"):
    """
    Fetch data for Indian stocks
    """
    data = {}
    for symbol in symbols:
        try:
            ticker = yf.Ticker(symbol)
            hist = ticker.history(period=period, interval=interval)
            if not hist.empty and len(hist) > 0:
                # Calculate additional metrics
                hist['returns'] = hist['Close'].pct_change()
                hist['volatility'] = hist['returns'].rolling(5).std() * np.sqrt(252)  # Annualized

                data[symbol] = {
                    'current_price': float(hist['Close'].iloc[-1]),
                    'open': float(hist['Open'].iloc[-1]),
                    'high': float(hist['High'].iloc[-1]),
                    'low': float(hist['Low'].iloc[-1]),
                    'volume': int(hist['Volume'].iloc[-1]) if not pd.isna(hist['Volume'].iloc[-1]) else 0,
                    'change_percent': float(((hist['Close'].iloc[-1] - hist['Open'].iloc[-1]) / hist['Open'].iloc[-1]) * 100),
                    'avg_volume_5d': float(hist['Volume'].rolling(5).mean().iloc[-1]) if len(hist) >= 5 else float(hist['Volume'].mean()),
                    'price_change_5d': float(((hist['Close'].iloc[-1] - hist['Close'].iloc[-5]) / hist['Close'].iloc[-5]) * 100) if len(hist) >= 5 else 0,
                    'volatility_5d': float(hist['volatility'].iloc[-1]) if not pd.isna(hist['volatility'].iloc[-1]) else 0,
                    'data': hist  # Keep full data for analysis
                }
            else:
                data[symbol] = None
        except Exception as e:
            data[symbol] = None
    return data

def calculate_rsi(prices, period=14):
    """
    Calculate Relative Strength Index
    """
    delta = prices.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def find_trading_opportunities(max_price=500, max_stocks=20):
    """
    Find Indian stocks with trading opportunities under max_price
    """
    # Expanded list of liquid Indian stocks under 500 INR (approx)
    indian_stocks = [
        # Deep value / low price (often volatile)
        "YESBANK.NS", "IDEA.NS", "SUZLON.NS", "RPOWER.NS",
        "PNB.NS", "CANBK.NS", "UNIONBANK.NS", "IDFCFIRSTB.NS",
        "BANKBARODA.NS", "INDIANB.NS", "UCOBANK.NS", "CENTRALBK.NS",
        "BANKINDIA.NS", "MAHABANK.NS",

        # Telecom
        "GTLINFRA.NS", "RCOM.NS", "TTML.NS",

        # Power
        "JPPOWER.NS", "ADANIPOWER.NS", "TATAPOWER.NS", "POWERGRID.NS", "NTPC.NS",

        # Oil & Gas
        "IOC.NS", "OIL.NS", "GAIL.NS", "HINDPETRO.NS", "BPCL.NS", "ONGC.NS",

        # Metals & Mining (check prices)
        "SAIL.NS", "NALCO.NS", "JINDALSTEL.NS", "VEDL.NS",

        # Others
        "RBK.NS", "BHEL.NS", "LT.NS", "TCS.NS", "INFY.NS",
        # Note: Some of the above might be >500, we'll filter

        # Additional small/mid cap opportunities
        "APOLLOHOSP.NS", "AUROPHARMA.NS", "DIVISLAB.NS", "DRREDDY.NS",
        "CIPLA.NS", "SUNPHARMA.NS", "TATACHEM.NS", "UPL.NS",
    ]

    # Filter to only include stocks likely under 500 INR based on recent knowledge
    # We'll fetch data and filter actual price later

    print(f"Screening {len(indian_stocks)} Indian stocks for opportunities...")
    stock_data = get_indian_stock_data(indian_stocks, period="10d")

    opportunities = []
    for symbol, data in stock_data.items():
        if data and data['current_price'] > 0 and data['current_price'] <= max_price:
            # Calculate additional scores

            # 1. Value score (lower price = higher score for small budget)
            value_score = min((500 - data['current_price']) / 500 * 50, 50)  # Max 50 points

            # 2. Momentum score (recent performance)
            momentum_score = 0
            if data['price_change_5d'] > -10:  # Not crashed too badly
                momentum_score = min(max(data['price_change_5d'] + 5, 0) * 5, 30)  # -5% to +25% -> 0-30

            # 3. Volume score (liquidity)
            volume_ratio = data['volume'] / max(data['avg_volume_5d'], 1) if data['avg_volume_5d'] > 0 else 0
            volume_score = min(volume_ratio * 20, 20)  # Max 20 points for high volume

            # 4. Volatility score (opportunity for profit)
            volatility_score = min(data['volatility_5d'] * 100, 20) if data['volatility_5d'] > 0 else 0  # Max 20

            # 5. RSI (if we can calculate)
            rsi_score = 0
            if 'data' in data and len(data['data']) >= 14:
                try:
                    rsi = calculate_rsi(data['data']['Close']).iloc[-1]
                    if not pd.isna(rsi):
                        # RSI 30-70 is neutral, <30 oversold (buy), >70 overbought (sell)
                        if rsi < 30:
                            rsi_score = (30 - rsi)  # 0-30 points for oversold
                        elif rsi > 70:
                            rsi_score = (rsi - 70)  # 0-30 points for overbought (could short, but we'll just avoid)
                        else:
                            rsi_score = 0
                except:
                    rsi_score = 0

            total_score = value_score + momentum_score + volume_score + volatility_score + rsi_score

            opportunities.append({
                'symbol': symbol,
                'price': data['current_price'],
                'change_percent': data['change_percent'],
                'volume': data['volume'],
                'avg_volume': data['avg_volume_5d'],
                'volatility': data['volatility_5d'],
                'price_change_5d': data['price_change_5d'],
                'score': total_score,
                'data': data
            })

    # Sort by score descending
    opportunities.sort(key=lambda x: x['score'], reverse=True)

    return opportunities[:max_stocks]

def generate_trading_signals(opportunities, budget=500):
    """
    Generate trading signals with risk management
    """
    if not opportunities:
        return []

    # Select top opportunities
    selected = opportunities[:5]  # Top 5 signals

    trades = []
    remaining_budget = budget

    for opp in selected:
        if remaining_budget < 50:  # Keep minimum buffer
            break

        symbol = opp['symbol']
        price = opp['price']
        data = opp['data']

        # Determine action based on multiple factors
        action = "HOLD"
        reason_parts = []

        # Check RSI for entry signals
        if 'data' in data and len(data['data']) >= 14:
            try:
                rsi = calculate_rsi(data['data']['Close']).iloc[-1]
                if not pd.isna(rsi):
                    if rsi < 30:
                        action = "BUY"
                        reason_parts.append(f"RSI {rsi:.1f} (oversold)")
                    elif rsi > 70:
                        action = "SELL"  # In real trading, might short or avoid
                        reason_parts.append(f"RSI {rsi:.1f} (overbought)")
            except:
                pass

        # Price action signals
        if action == "HOLD":
            # Buy on dip with volume
            if opp['change_percent'] < -0.5 and opp['volume'] > opp['avg_volume'] * 1.5:
                action = "BUY"
                reason_parts.append(f"Price down {opp['change_percent']:.2f}% with high volume")
            # Buy on weakness in uptrend
            elif opp['price_change_5d'] > 5 and opp['change_percent'] < -1:
                action = "BUY"
                reason_parts.append(f"Uptrend pullback: 5d {opp['price_change_5d']:.1f}%, today {opp['change_percent']:.2f}%")
            # Momentum buy
            elif opp['change_percent'] > 1 and opp['volume'] > opp['avg_volume'] * 2:
                action = "BUY"
                reason_parts.append(f"Strong momentum: {opp['change_percent']:.2f}% on 2x volume")
            # Profit taking
            elif opp['change_percent'] > 6:
                action = "SELL"
                reason_parts.append(f"Profit taking: up {opp['change_percent']:.2f}%")
            # Stop loss signal
            elif opp['change_percent'] < -5:
                action = "SELL"
                reason_parts.append(f"Stop loss triggered: down {opp['change_percent']:.2f}%")

        # If we have an action, calculate position size
        if action in ["BUY", "SELL"] and action != "HOLD":
            # Risk management: risk max 2% of budget per trade
            risk_per_trade = budget * 0.02

            # For BUY: calculate shares based on budget allocation (not risk)
            # For simplicity, we'll allocate equal portions
            allocation = budget / len(selected) if selected else budget
            if allocation > remaining_budget:
                allocation = remaining_budget

            shares = int(allocation // price)

            # Ensure we can buy at least 1 share
            if shares < 1:
                shares = 1 if price <= remaining_budget else 0

            if shares > 0:
                investment = shares * price

                # Calculate stop loss and target (for BUY signals)
                stop_loss = None
                target = None

                if action == "BUY":
                    # Stop loss: 3% below entry or support level
                    stop_loss = price * 0.97
                    # Target: 5% above entry or resistance level
                    target = price * 1.05

                    # Adjust based on volatility
                    volatility_adjustment = max(data['volatility_5d'] * 10, 2)  # At least 2%
                    stop_loss = price * (1 - volatility_adjustment/100)
                    target = price * (1 + volatility_adjustment*2/100)  # 2:1 reward/risk

                # For SELL signals (if we were shorting or had position)
                # Since we're starting fresh, we'll mostly have BUY signals

                if investment <= remaining_budget:
                    trades.append({
                        'symbol': symbol,
                        'action': action,
                        'shares': shares,
                        'price': price,
                        'investment': investment,
                        'stop_loss': stop_loss,
                        'target': target,
                        'reason': "; ".join(reason_parts) if reason_parts else "Signal generated",
                        'score': opp['score'],
                        'rsi': calculate_rsi(data['data']['Close']).iloc[-1] if 'data' in data and len(data['data']) >= 14 else None
                    })
                    remaining_budget -= investment

    return trades

def print_trading_signals(trades):
    """
    Print formatted trading signals
    """
    if not trades:
        print("No trading signals generated.")
        return

    print("\n" + "=" * 70)
    print("TRADING SIGNALS")
    print("=" * 70)

    for i, trade in enumerate(trades, 1):
        print(f"\n{i}. {trade['symbol']} - {trade['action']}")
        print(f"   Shares: {trade['shares']:>4} @ Rs.{trade['price']:>7.2f}")
        print(f"   Investment: Rs.{trade['investment']:>7.2f}")
        if trade['stop_loss']:
            print(f"   Stop Loss: Rs.{trade['stop_loss']:>7.2f} ({((trade['stop_loss']/trade['price'])-1)*100:>+5.1f}%)")
        if trade['target']:
            print(f"   Target: Rs.{trade['target']:>7.2f} ({((trade['target']/trade['price'])-1)*100:>+5.1f}%)")
        print(f"   Reason: {trade['reason']}")
        if trade['rsi']:
            print(f"   RSI: {trade['rsi']:>5.1f}")
        print(f"   Score: {trade['score']:>5.1f}")

def save_trading_plan(trades, budget):
    """
    Save trading plan to file
    """
    total_investment = sum(t['investment'] for t in trades)
    remaining = budget - total_investment

    try:
        with open('trading_plan_complete.txt', 'w', encoding='utf-8') as f:
            f.write(f"Indian Stock Trading AI - Complete Plan\n")
            f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Budget: {budget} INR\n")
            f.write(f"Total Investment: Rs.{total_investment:.2f}\n")
            f.write(f"Remaining: Rs.{remaining:.2f}\n")
            f.write("=" * 70 + "\n")

            for i, trade in enumerate(trades, 1):
                f.write(f"\n{i}. {trade['symbol']} - {trade['action']}\n")
                f.write(f"   Shares: {trade['shares']} @ Rs.{trade['price']:.2f}\n")
                f.write(f"   Investment: Rs.{trade['investment']:.2f}\n")
                if trade['stop_loss']:
                    f.write(f"   Stop Loss: Rs.{trade['stop_loss']:.2f}\n")
                if trade['target']:
                    f.write(f"   Target: Rs.{trade['target']:.2f}\n")
                f.write(f"   Reason: {trade['reason']}\n")
                if trade['rsi']:
                    f.write(f"   RSI: {trade['rsi']:.1f}\n")
                f.write(f"   Score: {trade['score']:.1f}\n")

            f.write("\n" + "=" * 70 + "\n")
            f.write(f"Total Investment: Rs.{total_investment:.2f}\n")
            f.write(f"Remaining Budget: Rs.{remaining:.2f}\n")
            f.write(f"Number of Positions: {len(trades)}\n")

        print(f"\nTrading plan saved to trading_plan_complete.txt")
    except Exception as e:
        print(f"Warning: Could not save trading plan: {e}")

def main():
    print("=" * 70)
    print("INDIAN STOCK TRADING AI")
    print("Budget: 500 INR | Goal: Generate Profit")
    print("=" * 70)

    # Find trading opportunities
    opportunities = find_trading_opportunities(max_price=500, max_stocks=15)

    if not opportunities:
        print("No trading opportunities found.")
        return

    print(f"\nFound {len(opportunities)} trading opportunities:")
    print("-" * 70)
    print(f"{'#':<3} {'Symbol':<12} {'Price':<8} {'Change':<8} {'Volume':<12} {'Score':<6}")
    print("-" * 70)

    for i, opp in enumerate(opportunities[:10], 1):
        print(f"{i:<3} {opp['symbol']:<12} Rs.{opp['price']:<7.2f} "
              f"{opp['change_percent']:>+6.2f}% {opp['volume']:>11,.0f} {opp['score']:>5.1f}")

    # Generate trading signals
    trades = generate_trading_signals(opportunities, budget=500)

    # Print signals
    print_trading_signals(trades)

    # Save plan
    save_trading_plan(trades, budget=500)

    # Summary
    total_investment = sum(t['investment'] for t in trades)
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Total Signals Generated: {len(trades)}")
    print(f"Total Investment: Rs.{total_investment:.2f}")
    print(f"Remaining Budget: Rs.{500 - total_investment:.2f}")
    print(f"Positions: {len(trades)}")

    if trades:
        print("\nNext Steps:")
        print("1. Monitor these positions during market hours")
        print("2. Consider setting actual stop loss and target orders")
        print("3. Review performance at end of day/adjust strategy")
        print("4. Consider paper trading first to test strategy")

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"Error running trading AI: {e}")
        import traceback
        traceback.print_exc()