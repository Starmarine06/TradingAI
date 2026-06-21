import sys
sys.path.insert(0, '.')
from trading_dashboard import prepare_data

print("Calling prepare_data with days=250 (default)")
result = prepare_data('YESBANK.NS')
print(f"Result: {result}")
if result is not None:
    X, y, df = result
    print(f"X shape: {X.shape}, y shape: {y.shape}, df shape: {df.shape}")
else:
    print("prepare_data returned None")