import warnings, sys
warnings.filterwarnings('ignore')
sys.path.append('.')

from indian_trading_engine_improved import walk_forward_backtest
import time

print("Testing improved engine with minimal data...")
start_time = time.time()

try:
    # Test with 1 year to get quick result
    acc, n_sig, rdf = walk_forward_backtest('RELIANCE.NS', years=1, confidence=0.65, verbose=True)

    elapsed = time.time() - start_time
    print(f"Completed in {elapsed:.1f} seconds")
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
        print("Accuracy: N/A")

except Exception as e:
    elapsed = time.time() - start_time
    print(f"Error after {elapsed:.1f} seconds: {e}")
    import traceback
    traceback.print_exc()