#!/usr/bin/env python3
import sys
sys.path.append('.')

from indian_trading_engine import run_quick_backtest

print("Testing original engine...")
result = run_quick_backtest('RELIANCE.NS', years=2, confidence=0.62)
print(f"Result: {result}")

if result.get('accuracy') is not None:
    print(f"Accuracy: {result['accuracy']:.2%}")
else:
    print("Accuracy: N/A")