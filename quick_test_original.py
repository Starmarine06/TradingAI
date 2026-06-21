#!/usr/bin/env python3
import warnings
warnings.filterwarnings('ignore')

import sys
import time
sys.path.append('.')

print("Testing original engine on RELIANCE.NS (1 year)...")
start_time = time.time()

try:
    from indian_trading_engine import walk_forward_backtest
    acc, n_sig, rdf = walk_forward_backtest('RELIANCE.NS', years=1, confidence=0.62, verbose=True)

    elapsed = time.time() - start_time
    print(f"\nCompleted in {elapsed:.1f} seconds")
    print(f"Accuracy: {acc}")
    print(f"Number of signals: {n_sig}")

    if acc is not None:
        print(f"Accuracy: {acc:.2%}")
        if acc >= 0.80:
            print("SUCCESS: >=80% accuracy achieved!")
        elif acc >= 0.70:
            print("GOOD: >=70% accuracy")
        else:
            print("BELOW TARGET: <70% accuracy")
    else:
        print("Accuracy: N/A (insufficient data or signals)")

except Exception as e:
    elapsed = time.time() - start_time
    print(f"Error after {elapsed:.1f} seconds: {e}")
    import traceback
    traceback.print_exc()