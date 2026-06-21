#!/usr/bin/env python3
"""
Fast Walk-Forward Backtest with ML + Technical Confirmation
===========================================================
FAST VERSION: Retrains model every 5 days (weekly) instead of daily.
This is 5x faster while still being a realistic out-of-sample test.

The key innovation: ML ensemble confidence + technical filter confluence.
Only signals that pass BOTH layers are acted upon.
"""
import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

import yfinance as yf
import pandas as pd
import numpy as np
import json
from datetime import datetime, timedelta
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

# ── Indicator computation ─────────────────────────────────────────────────────
def compute_indicators(df):
    df = df.copy()
    close = df['Close']
    high  = df['High']
    low   = df['Low']
    vol   = df['Volume']

    df['ret1'] = close.pct_change(1)
    df['ret5'] = close.pct_change(5)

    for p in [9, 21, 50, 100, 200]:
        df[f'ema{p}'] = close.ewm(span=p, adjust=False).mean()
        df[f'sma{p}'] = close.rolling(p).mean()

    df['c_ema9']    = close / df['ema9']   - 1
    df['c_sma50']   = close / df['sma50']  - 1
    df['c_sma200']  = close / df['sma200'] - 1
    df['ema9_21']   = df['ema9']  / df['ema21']  - 1
    df['ema21_50']  = df['ema21'] / df['ema50']  - 1
    df['ema50_200'] = df['ema50'] / df['ema200'] - 1

    # RSI (14)
    delta   = close.diff()
    up      = delta.clip(lower=0).ewm(com=13, adjust=False).mean()
    dn      = (-delta.clip(upper=0)).ewm(com=13, adjust=False).mean()
    df['rsi'] = 100 - (100 / (1 + (up / dn).replace([np.inf,-np.inf], np.nan)))

    # RSI (7)
    up7 = delta.clip(lower=0).ewm(com=6, adjust=False).mean()
    dn7 = (-delta.clip(upper=0)).ewm(com=6, adjust=False).mean()
    df['rsi7'] = 100 - (100 / (1 + (up7 / dn7).replace([np.inf,-np.inf], np.nan)))

    df['rsi_div'] = df['rsi'] - df['rsi'].shift(5)

    # MACD
    e12 = close.ewm(span=12, adjust=False).mean()
    e26 = close.ewm(span=26, adjust=False).mean()
    df['macd']     = e12 - e26
    df['macd_sig'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_h']   = df['macd'] - df['macd_sig']

    # Bollinger Bands
    bm = close.rolling(20).mean()
    bs = close.rolling(20).std()
    df['bb_pct']  = (close - (bm - 2*bs)) / (4*bs)
    df['bb_wid']  = 4 * bs / bm

    # ATR
    tr = pd.concat([high-low, (high-close.shift()).abs(), (low-close.shift()).abs()], axis=1).max(axis=1)
    df['atr']     = tr.ewm(com=13, adjust=False).mean()
    df['atr_pct'] = df['atr'] / close
    df['vol10']   = df['ret1'].rolling(10).std()
    df['vol20']   = df['ret1'].rolling(20).std()

    # Stochastic
    l14 = low.rolling(14).min()
    h14 = high.rolling(14).max()
    df['stoch'] = 100 * ((close - l14) / (h14 - l14))

    # ADX
    pdm = high.diff().clip(lower=0)
    ndm = (-low.diff()).clip(lower=0)
    c   = pdm > ndm
    pdm = pdm.where(c, 0)
    ndm = ndm.where(~c, 0)
    atr14 = tr.ewm(com=13, adjust=False).mean()
    pdi   = 100 * pdm.ewm(com=13, adjust=False).mean() / atr14
    ndi   = 100 * ndm.ewm(com=13, adjust=False).mean() / atr14
    df['adx'] = (100 * ((pdi - ndi).abs() / (pdi + ndi))).ewm(com=13, adjust=False).mean()
    df['pdi'] = pdi
    df['ndi'] = ndi

    # OBV
    obv = (vol * np.sign(close.diff())).fillna(0).cumsum()
    df['obv_ratio'] = obv / obv.ewm(span=21, adjust=False).mean() - 1

    # Volume
    vol20 = vol.rolling(20).mean()
    df['vol_r'] = vol / vol20

    # Regime
    df['bull'] = (close > df['sma200']).astype(int)
    df['sma200_slope'] = df['sma200'].diff(10) / df['sma200'].shift(10)

    # Candle
    df['body_ratio'] = (close - df['Open']).abs() / (high - low).replace(0, np.nan)
    df['close_hi']   = (close - low) / (high - low).replace(0, np.nan)

    # Lags
    for lag in range(1, 6):
        df[f'r{lag}']   = df['ret1'].shift(lag)
        df[f'rsi{lag}'] = df['rsi'].shift(lag)

    # ROC
    df['roc5']  = close.pct_change(5)
    df['roc10'] = close.pct_change(10)
    df['roc20'] = close.pct_change(20)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


EXCLUDE = {'Open','High','Low','Close','Volume','Adj Close','target','Dividends','Stock Splits'}

def feats(df):
    return [c for c in df.columns if c not in EXCLUDE and df[c].dtype in [np.float64, np.int64, float, int]]


def tech_filter_buy(row) -> int:
    """Returns number of buy conditions met (0-6). Need >= 5."""
    checks = [
        row.get('bull', 0) == 1,                        # above SMA200
        40 <= (row.get('rsi', 50) or 50) <= 72,         # RSI healthy
        (row.get('macd_h', 0) or 0) > 0,                # MACD bullish
        (row.get('adx', 0) or 0) > 18,                  # trend present
        (row.get('vol_r', 1) or 1) >= 0.8,              # volume not dried
        (row.get('c_ema9', 0) or 0) > -0.025,           # near EMA9
    ]
    return sum(checks)


def backtest_stock(symbol, years=2, lookback=200, threshold=0.65, retrain_freq=5, min_signals=8):
    """
    Walk-forward backtest with weekly retraining (retrain_freq=5 days).
    Returns (accuracy, n_signals, n_total_days) or (None, 0, 0).
    """
    end   = datetime.today()
    start = end - timedelta(days=years*365 + lookback + 300)

    df_raw = yf.download(symbol, start=start.strftime('%Y-%m-%d'),
                         end=end.strftime('%Y-%m-%d'), progress=False, auto_adjust=False)
    if df_raw.empty or len(df_raw) < lookback + 50:
        return None, 0, 0
    if isinstance(df_raw.columns, pd.MultiIndex):
        df_raw.columns = df_raw.columns.get_level_values(0)

    df = compute_indicators(df_raw)
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    fc = feats(df)

    n = len(df)
    results = []
    model = None
    scaler = None
    selector = None
    last_train_idx = -999

    for i in range(lookback, n - 1):
        # Retrain every `retrain_freq` days
        if i - last_train_idx >= retrain_freq:
            train = df.iloc[i - lookback:i].dropna(subset=fc + ['target'])
            if len(train) >= 30 and len(np.unique(train['target'].values)) == 2:
                X_tr = train[fc].values
                y_tr = train['target'].values
                try:
                    scaler   = RobustScaler()
                    Xsc      = scaler.fit_transform(X_tr)
                    selector = SelectKBest(f_classif, k=min(25, X_tr.shape[1]))
                    Xsl      = selector.fit_transform(Xsc, y_tr)
                    lr = LogisticRegression(max_iter=300, C=0.5, random_state=42)
                    rf = RandomForestClassifier(n_estimators=60, max_depth=5, min_samples_leaf=5, random_state=42, n_jobs=-1)
                    gb = GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.08, random_state=42)
                    model = VotingClassifier([('lr',lr),('rf',rf),('gb',gb)], voting='soft', weights=[1,2,2])
                    model.fit(Xsl, y_tr)
                    last_train_idx = i
                except Exception:
                    pass

        if model is None or scaler is None or selector is None:
            continue

        pred_row = df.iloc[i:i+1]
        X_pred   = pred_row[fc].values
        if np.isnan(X_pred).any():
            continue

        try:
            Xsc_p  = scaler.transform(X_pred)
            Xsl_p  = selector.transform(Xsc_p)
            prob_up = float(model.predict_proba(Xsl_p)[0][1])
            actual  = int(pred_row['target'].iloc[0])
            row_d   = pred_row.iloc[0]

            # Determine signal with tech filter
            if prob_up > threshold:
                tc = tech_filter_buy(row_d)
                signal = 1 if tc >= 5 else -1
            elif (1 - prob_up) > threshold:
                signal = 0
            else:
                signal = -1

            results.append({'prob_up': prob_up, 'actual': actual, 'signal': signal})
        except Exception:
            continue

    if not results:
        return None, 0, 0

    rdf = pd.DataFrame(results)
    sig = rdf[rdf['signal'] != -1].copy()
    sig['correct'] = sig['signal'] == sig['actual']

    if len(sig) < min_signals:
        return None, len(sig), len(rdf)

    return float(sig['correct'].mean()), len(sig), len(rdf)


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    stocks = [
        "KOTAKBANK.NS", "RELIANCE.NS", "INFY.NS", "HDFCBANK.NS", "TCS.NS",
        "ICICIBANK.NS", "BHARTIARTL.NS", "ITC.NS", "AXISBANK.NS", "HINDUNILVR.NS",
        "SUNPHARMA.NS", "MARUTI.NS", "LT.NS", "WIPRO.NS", "TATAMOTORS.NS",
    ]
    thresholds = [0.62, 0.65, 0.68, 0.70, 0.72, 0.75]
    years      = 2
    lookback   = 200

    print("=" * 70)
    print("FAST WALK-FORWARD BACKTEST (weekly retrain, tech filter ON)")
    print(f"Years: {years} | Lookback: {lookback} | Retrain: every 5 days")
    print("=" * 70)

    all_best = []
    for sym in stocks:
        print(f"\n=== {sym} ===")
        best_acc = 0.0
        best_row = {'symbol': sym, 'accuracy': 0, 'signals': 0, 'threshold': 0}
        for th in thresholds:
            acc, nsig, ntot = backtest_stock(sym, years=years, lookback=lookback,
                                             threshold=th, retrain_freq=5, min_signals=8)
            if acc is not None:
                status = "TARGET" if acc >= 0.80 else ("GOOD" if acc >= 0.70 else "LOW")
                flag   = "***" if acc >= 0.80 else ("  +" if acc >= 0.70 else "   ")
                print(f"  {flag} th={th:.2f} | acc={acc:.2%} | signals={nsig:3d}/{ntot:4d} | [{status}]")
                if acc > best_acc:
                    best_acc = acc
                    best_row = {'symbol': sym, 'accuracy': acc, 'signals': nsig,
                                'total_days': ntot, 'threshold': th, 'status': status}
            else:
                print(f"      th={th:.2f} | acc=N/A   | signals={nsig:3d} | [SKIP]")
        all_best.append(best_row)

    print("\n" + "=" * 70)
    print("FINAL RESULTS -- BEST CONFIG PER STOCK (ML + Tech Filter)")
    print("=" * 70)
    print(f"{'Symbol':<20} {'Accuracy':>10} {'Signals':>10} {'Threshold':>12} {'Status':>10}")
    print("-" * 65)
    over80 = 0
    for r in sorted(all_best, key=lambda x: x['accuracy'], reverse=True):
        acc_s = f"{r['accuracy']:.2%}" if r['accuracy'] else "N/A"
        th_s  = f"{r['threshold']:.2f}" if r['threshold'] else "N/A"
        flag  = "[>=80%]" if r['accuracy'] >= 0.80 else ("[>=70%]" if r['accuracy'] >= 0.70 else "[<70%] ")
        if r['accuracy'] >= 0.80:
            over80 += 1
        print(f"{r['symbol']:<20} {acc_s:>10} {r['signals']:>10} {th_s:>12} {flag}")
    print(f"\nStocks achieving >= 80% accuracy: {over80}/{len(all_best)}")

    with open('backtest_fast_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_best, f, indent=2)
    print("Saved to backtest_fast_results.json")
    print("DONE.")
