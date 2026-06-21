from indian_trading_engine import run_quick_backtest
import sys

try:
    result = run_quick_backtest('RELIANCE.NS', years=3, confidence=0.62)
    print("Result:", result)
    if result.get('accuracy') is not None:
        print(f"Accuracy: {result['accuracy']:.2%}")
    else:
        print("Accuracy: N/A")
except Exception as e:
    print(f"Error: {e}")
    import traceback
    traceback.print_exc()