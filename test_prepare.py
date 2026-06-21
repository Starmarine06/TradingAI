import sys
sys.path.insert(0, '.')
from trading_dashboard import prepare_data

X, y, df = prepare_data('YESBANK.NS', days=250)
if X is None:
    print('prepare_data returned None')
else:
    print('X shape:', X.shape)
    print('y shape:', y.shape)
    print('df shape:', df.shape)
    print('df columns:', list(df.columns))
    if 'target' in df.columns:
        print('Last row target:', df.iloc[-1]['target'])
    else:
        print('No target column')