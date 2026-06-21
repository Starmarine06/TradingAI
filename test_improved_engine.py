#!/usr/bin/env python3
"""Test the improved trading engine"""

import sys
import os

try:
    # Test importing the improved engine
    sys.path.append(os.getcwd())
    from indian_trading_engine_improved import run_quick_backtest, LiveTradingEngine
    print("SUCCESS: Successfully imported improved engine")

    # Test quick backtest on a small sample
    print("\nTesting quick backtest on RELIANCE.NS...")
    result = run_quick_backtest('RELIANCE.NS', years=2, confidence=0.65)  # Reduced years for faster test

    if result.get('accuracy') is not None:
        accuracy = result['accuracy']
        print(f"ACCURACY: {accuracy:.2%}")
        print(f"SIGNALS: {result['signals']}")
        if accuracy >= 0.80:
            print("TARGET ACHIEVED: >=80% accuracy!")
        elif accuracy >= 0.70:
            print("GOOD: >=70% accuracy")
        else:
            print("BELOW TARGET: <70% accuracy")
    else:
        print("WARNING: Could not calculate accuracy (insufficient signals or data)")

    print("Full result:", result)

except Exception as e:
    print(f"ERROR: {e}")
    import traceback
    traceback.print_exc()