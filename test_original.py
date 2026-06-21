import warnings
warnings.filterwarnings('ignore')

from indian_trading_engine import run_quick_backtest

print("Testing original engine on RELIANCE.NS...")
result = run_quick_backtest('RELIANCE.NS', years=3, confidence=0.62)

print(f"Full result: {result}")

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