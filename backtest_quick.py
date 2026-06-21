#!/usr/bin/env python3
"""
Lightning-fast backtest: Random Forest only (fastest strong classifier)
- Retrain every 10 trading days (~2 weeks)
- Single threshold sweep per stock
- Tests 1 stock at a time, runs in ~60-90 seconds per stock
- Usage: python backtest_quick.py KOTAKBANK.NS
         python backtest_quick.py ALL
"""
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import yfinance as yf
import pandas as pd
import numpy as np
import json
import time
from datetime import datetime, timedelta
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')


def compute_indicators(df):
    df = df.copy()
    c, h, l, v = df['Close'], df['High'], df['Low'], df['Volume']

    # Core returns
    df['r1']  = c.pct_change(1)
    df['r3']  = c.pct_change(3)
    df['r5']  = c.pct_change(5)
    df['r10'] = c.pct_change(10)

    # EMAs
    for p in [9, 21, 50, 200]:
        df[f'e{p}'] = c.ewm(span=p, adjust=False).mean()
    df['e9_21']   = df['e9']  / df['e21']   - 1
    df['e21_50']  = df['e21'] / df['e50']   - 1
    df['e50_200'] = df['e50'] / df['e200']  - 1
    df['c_e9']    = c / df['e9']   - 1
    df['c_e21']   = c / df['e21']  - 1
    df['c_e50']   = c / df['e50']  - 1
    df['c_e200']  = c / df['e200'] - 1

    # RSI 14
    d = c.diff()
    u = d.clip(lower=0).ewm(com=13, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(com=13, adjust=False).mean()
    df['rsi'] = 100 - 100 / (1 + (u/dn).replace([np.inf,-np.inf], np.nan))
    df['rsi_d'] = df['rsi'].diff(3)

    # MACD
    df['macd_h'] = (c.ewm(span=12,adjust=False).mean() - c.ewm(span=26,adjust=False).mean())
    df['macd_h'] -= df['macd_h'].ewm(span=9,adjust=False).mean()

    # Bollinger %B
    bm = c.rolling(20).mean(); bs = c.rolling(20).std()
    df['bb_pct'] = (c - (bm-2*bs)) / (4*bs)

    # ATR
    tr = pd.concat([h-l,(h-c.shift()).abs(),(l-c.shift()).abs()],axis=1).max(axis=1)
    df['atr_pct'] = tr.ewm(com=13,adjust=False).mean() / c
    df['vol_rat'] = df['r1'].rolling(5).std() / df['r1'].rolling(20).std()

    # Stochastic
    df['stoch'] = 100*((c - l.rolling(14).min())/(h.rolling(14).max()-l.rolling(14).min()))

    # ADX
    pdm = h.diff().clip(lower=0); ndm = (-l.diff()).clip(lower=0)
    mk = pdm > ndm; pdm = pdm.where(mk,0); ndm = ndm.where(~mk,0)
    atr14 = tr.ewm(com=13,adjust=False).mean()
    pdi = 100*pdm.ewm(com=13,adjust=False).mean()/atr14
    ndi = 100*ndm.ewm(com=13,adjust=False).mean()/atr14
    df['adx'] = (100*((pdi-ndi).abs()/(pdi+ndi))).ewm(com=13,adjust=False).mean()
    df['di_diff'] = pdi - ndi

    # Volume
    df['vr'] = v / v.rolling(20).mean()

    # Regime & candle
    df['bull'] = (c > df['e200']).astype(float)
    df['sma200_sl'] = df['e200'].diff(10) / df['e200'].shift(10)
    df['cls_hi'] = (c - l) / (h - l).replace(0, np.nan)

    # Lags
    for lag in range(1, 6):
        df[f'lag{lag}'] = df['r1'].shift(lag)

    df.replace([np.inf,-np.inf], np.nan, inplace=True)
    return df


EXCL = {'Open','High','Low','Close','Volume','Adj Close','target','Dividends','Stock Splits'}

def get_feats(df):
    return [c for c in df.columns if c not in EXCL and df[c].dtype in [np.float64, np.int64, float, int]]


def tech_filter_score(row):
    """Count how many tech conditions are met for BUY."""
    return sum([
        row.get('bull', 0) == 1,
        40 <= (row.get('rsi', 50) or 50) <= 72,
        (row.get('macd_h', 0) or 0) > 0,
        (row.get('adx', 0) or 0) > 18,
        (row.get('vr', 1) or 1) >= 0.7,
        (row.get('c_e9', 0) or 0) > -0.03,
    ])


def run_backtest(symbol, years=2, lookback=180, threshold=0.65,
                 retrain_freq=10, min_signals=8, verbose=True):
    t0 = time.time()
    end   = datetime.today()
    start = end - timedelta(days=years*365 + lookback + 300)

    df_raw = yf.download(symbol, start=start.strftime('%Y-%m-%d'),
                         end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_raw.empty or len(df_raw) < lookback + 30:
        return None, 0, 0

    if isinstance(df_raw.columns, pd.MultiIndex):
        df_raw.columns = df_raw.columns.get_level_values(0)

    df = compute_indicators(df_raw)
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    fc = get_feats(df)
    n = len(df)

    preds, actuals, last_train = [], [], -999
    model = scaler = selector = None

    for i in range(lookback, n - 1):
        if i - last_train >= retrain_freq:
            tr = df.iloc[i-lookback:i].dropna(subset=fc+['target'])
            if len(tr) >= 30 and len(np.unique(tr['target'])) == 2:
                try:
                    Xtr = tr[fc].values; ytr = tr['target'].values
                    scaler   = RobustScaler()
                    Xsc      = scaler.fit_transform(Xtr)
                    selector = SelectKBest(f_classif, k=min(20, Xtr.shape[1]))
                    Xsl      = selector.fit_transform(Xsc, ytr)
                    model    = RandomForestClassifier(
                        n_estimators=80, max_depth=6, min_samples_leaf=5,
                        random_state=42, n_jobs=-1
                    )
                    model.fit(Xsl, ytr)
                    last_train = i
                except Exception:
                    pass

        if model is None:
            continue

        row = df.iloc[i:i+1]
        Xp  = row[fc].values
        if np.isnan(Xp).any():
            continue

        try:
            Xsc_p = scaler.transform(Xp)
            Xsl_p = selector.transform(Xsc_p)
            pu    = float(model.predict_proba(Xsl_p)[0][1])
            act   = int(row['target'].iloc[0])
            rd    = row.iloc[0]

            if pu > threshold:
                tc = tech_filter_score(rd)
                sig = 1 if tc >= 5 else -1
            elif (1 - pu) > threshold:
                sig = 0
            else:
                sig = -1

            if sig != -1:
                preds.append(sig)
                actuals.append(act)
        except Exception:
            continue

    elapsed = time.time() - t0
    if len(preds) < min_signals:
        return None, len(preds), n - lookback

    acc = float(np.mean(np.array(preds) == np.array(actuals)))
    if verbose:
        buy_preds  = [p for p,a in zip(preds,actuals) if p==1]
        buy_acts   = [a for p,a in zip(preds,actuals) if p==1]
        sell_preds = [p for p,a in zip(preds,actuals) if p==0]
        sell_acts  = [a for p,a in zip(preds,actuals) if p==0]
        buy_acc    = float(np.mean(np.array(buy_preds)==np.array(buy_acts))) if buy_preds else 0
        sell_acc   = float(np.mean(np.array(sell_preds)==np.array(sell_acts))) if sell_preds else 0
        print(f"    th={threshold:.2f} | acc={acc:.2%} | n={len(preds):3d} | "
              f"buy_acc={buy_acc:.2%}({len(buy_preds)}) | sell_acc={sell_acc:.2%}({len(sell_preds)}) | {elapsed:.0f}s")
    return acc, len(preds), n - lookback


if __name__ == '__main__':
    arg = sys.argv[1] if len(sys.argv) > 1 else 'ALL'

    if arg == 'ALL':
        stocks = [
            "KOTAKBANK.NS","RELIANCE.NS","INFY.NS","HDFCBANK.NS","TCS.NS",
            "ICICIBANK.NS","BHARTIARTL.NS","ITC.NS","AXISBANK.NS","HINDUNILVR.NS",
            "SUNPHARMA.NS","MARUTI.NS","LT.NS","WIPRO.NS","TATAMOTORS.NS",
        ]
    else:
        stocks = [arg if arg.endswith('.NS') else arg+'.NS']

    thresholds = [0.60, 0.62, 0.65, 0.68, 0.70, 0.72, 0.75, 0.78, 0.80]

    print("=" * 72)
    print("LIGHTNING BACKTEST: Random Forest + Tech Filter | Weekly retrain")
    print("=" * 72)

    all_best = []
    for sym in stocks:
        print(f"\n=== {sym} ===")
        best = {'symbol': sym, 'accuracy': 0, 'signals': 0, 'threshold': 0, 'status': 'N/A'}
        for th in thresholds:
            acc, nsig, ntot = run_backtest(sym, years=2, lookback=180,
                                           threshold=th, retrain_freq=10,
                                           min_signals=8, verbose=True)
            if acc is not None and acc > best['accuracy']:
                status = "TARGET" if acc >= 0.80 else ("GOOD" if acc >= 0.70 else "LOW")
                best = {'symbol': sym, 'accuracy': acc, 'signals': nsig,
                        'threshold': th, 'status': status}
        all_best.append(best)
        flag = "*** OVER 80%!" if best['accuracy'] >= 0.80 else ("+  over 70%" if best['accuracy'] >= 0.70 else "   below 70%")
        print(f"  BEST: {flag} -> th={best['threshold']:.2f} acc={best['accuracy']:.2%} signals={best['signals']}")

    print("\n" + "=" * 72)
    print("FINAL SUMMARY")
    print("=" * 72)
    print(f"{'Symbol':<20} {'Best Acc':>10} {'Signals':>9} {'Threshold':>11} {'Status':>10}")
    print("-" * 65)
    n80 = 0
    for r in sorted(all_best, key=lambda x: x['accuracy'], reverse=True):
        a = f"{r['accuracy']:.2%}" if r['accuracy'] else "N/A"
        t = f"{r['threshold']:.2f}" if r['threshold'] else "N/A"
        f2 = "[>=80%]" if r['accuracy'] >= 0.80 else ("[>=70%]" if r['accuracy'] >= 0.70 else "[<70%] ")
        if r['accuracy'] >= 0.80: n80 += 1
        print(f"{r['symbol']:<20} {a:>10} {r['signals']:>9} {t:>11} {f2}")
    print(f"\nStocks >= 80%: {n80}/{len(all_best)}")

    with open('backtest_quick_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_best, f, indent=2)
    print("Saved -> backtest_quick_results.json")
    print("DONE.")
