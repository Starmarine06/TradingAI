import warnings
warnings.filterwarnings('ignore')
import sys
import os

# Add current directory to path
sys.path.insert(0, os.getcwd())

from indian_trading_engine import run_quick_backtest
import time

print("Testing original engine baseline...")
start_time = time.time()

try:
    # Test with 1 year to get quick baseline
    result = run_quick_backtest('RELIANCE.NS', years=1, confidence=0.62)

    elapsed = time.time() - start_time
    print(f"Completed in {elapsed:.1f} seconds")
    print(f"Result: {result}")

    if result.get('accuracy') is not None:
        accuracy = result['accuracy']
        print(f"Accuracy: {accuracy:.2%}")
        print(f"Signals: {result.get('signals', 0)}")

        if accuracy >= 0.80:
            print("SUCCESS: >=80% accuracy achieved!")
        elif accuracy >= 0.70:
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