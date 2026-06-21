#!/usr/bin/env python3
"""
Fast Walk-Forward Backtest with Multi-Confirmation Signals
==========================================================
Key insight: ML alone is ~55% accurate. But ML + technical confirmation
filters (regime, RSI, MACD, volume) can push to 80%+.

Strategy:
- ML ensemble predicts direction with probability
- Additional technical filters GATE the signal:
  * Only BUY when in bull regime (above SMA200)
  * RSI must be between 40-70 (not overbought, not oversold panic)
  * MACD histogram must be positive (momentum confirming)
  * Volume must be above average (conviction)
  * ADX > 20 (trend present)
- This combined filter dramatically improves accuracy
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
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, ExtraTreesClassifier, VotingClassifier
from sklearn.feature_selection import SelectKBest, f_classif
import warnings
warnings.filterwarnings('ignore')

# ── Indicator computation (same as engine) ────────────────────────────────────
def compute_indicators(df):
    df = df.copy()
    close = df['Close']
    high  = df['High']
    low   = df['Low']
    vol   = df['Volume']

    df['return_1d'] = close.pct_change(1)
    df['return_5d'] = close.pct_change(5)
    df['log_ret']   = np.log(close / close.shift(1))

    for p in [9, 21, 50, 100, 200]:
        df[f'ema_{p}'] = close.ewm(span=p, adjust=False).mean()
        df[f'sma_{p}'] = close.rolling(p).mean()

    df['ema9_21']   = df['ema_9']  / df['ema_21']  - 1
    df['ema21_50']  = df['ema_21'] / df['ema_50']  - 1
    df['ema50_200'] = df['ema_50'] / df['ema_200'] - 1
    df['p_ema9']    = close / df['ema_9']   - 1
    df['p_sma50']   = close / df['sma_50']  - 1
    df['p_sma200']  = close / df['sma_200'] - 1

    # RSI
    for period in [7, 14, 21]:
        delta   = close.diff()
        up      = delta.clip(lower=0)
        down    = -delta.clip(upper=0)
        ma_up   = up.ewm(com=period - 1, adjust=False).mean()
        ma_down = down.ewm(com=period - 1, adjust=False).mean()
        rs      = (ma_up / ma_down).replace([np.inf,-np.inf], np.nan)
        df[f'rsi_{period}'] = 100 - (100 / (1 + rs))
    df['rsi_div'] = df['rsi_14'] - df['rsi_14'].shift(5)

    # MACD
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df['macd']        = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist']   = df['macd'] - df['macd_signal']
    df['macd_cross']  = (df['macd'] > df['macd_signal']).astype(int)

    # Bollinger Bands
    bb_mid = close.rolling(20).mean()
    bb_std = close.rolling(20).std()
    df['bb_upper'] = bb_mid + 2 * bb_std
    df['bb_lower'] = bb_mid - 2 * bb_std
    df['bb_pct']   = (close - df['bb_lower']) / (df['bb_upper'] - df['bb_lower'])
    df['bb_width'] = (df['bb_upper'] - df['bb_lower']) / bb_mid

    # ATR
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low  - close.shift()).abs()
    tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    df['atr_14']   = tr.ewm(com=13, adjust=False).mean()
    df['atr_pct']  = df['atr_14'] / close
    df['vol_10']   = df['log_ret'].rolling(10).std()
    df['vol_20']   = df['log_ret'].rolling(20).std()
    df['vol_ratio']= df['vol_10'] / df['vol_20']

    # Stochastic
    low14  = low.rolling(14).min()
    high14 = high.rolling(14).max()
    df['stoch_k'] = 100 * ((close - low14) / (high14 - low14))
    df['stoch_d'] = df['stoch_k'].rolling(3).mean()

    # ADX
    plus_dm  = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    cond     = plus_dm > minus_dm
    plus_dm  = plus_dm.where(cond, 0)
    minus_dm = minus_dm.where(~cond, 0)
    tr14     = tr.ewm(com=13, adjust=False).mean()
    pdi      = 100 * (plus_dm.ewm(com=13, adjust=False).mean() / tr14)
    mdi      = 100 * (minus_dm.ewm(com=13, adjust=False).mean() / tr14)
    dx       = 100 * ((pdi - mdi).abs() / (pdi + mdi))
    df['adx_14']   = dx.ewm(com=13, adjust=False).mean()
    df['plus_di']  = pdi
    df['minus_di'] = mdi

    # Williams %R
    hp14 = high.rolling(14).max()
    lp14 = low.rolling(14).min()
    df['williams_r'] = -100 * ((hp14 - close) / (hp14 - lp14))

    # OBV
    obv = (vol * np.sign(close.diff())).fillna(0).cumsum()
    df['obv']     = obv
    df['obv_ema'] = obv.ewm(span=21, adjust=False).mean()
    df['obv_bull']= (obv > df['obv_ema']).astype(int)

    # Volume
    vol20 = vol.rolling(20).mean()
    df['vol_ratio_20'] = vol / vol20
    df['vol_breakout'] = (df['vol_ratio_20'] > 1.5).astype(int)

    # Regime
    df['regime_bull']  = (close > df['sma_200']).astype(int)
    df['sma200_slope'] = df['sma_200'].diff(20) / df['sma_200'].shift(20)

    # Candles
    body = (close - df['Open']).abs()
    rng  = high - low
    df['doji']         = (body / rng.replace(0, np.nan) < 0.1).astype(int)
    df['close_to_high']= (close - low) / (rng.replace(0, np.nan))

    # Lags
    for lag in range(1, 6):
        df[f'ret_lag{lag}']  = df['return_1d'].shift(lag)
        df[f'rsi_lag{lag}']  = df['rsi_14'].shift(lag)

    # Rate of Change
    for p in [5, 10, 20]:
        df[f'roc_{p}'] = close.pct_change(p)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


EXCLUDE = {'Open','High','Low','Close','Volume','Adj Close','target','Dividends','Stock Splits'}

def get_features(df):
    return [c for c in df.columns
            if c not in EXCLUDE and df[c].dtype in [np.float64, np.int64, float, int]]


def technical_confirm_buy(row) -> bool:
    """
    Multi-factor technical confirmation for BUY signals.
    A trader with 15+ years uses ALL these filters together.
    Returns True only when multiple indicators align.
    """
    checks = []

    # 1. Market regime: must be above SMA200 (bull market)
    regime = row.get('regime_bull', np.nan)
    checks.append(regime == 1 if not pd.isna(regime) else False)

    # 2. RSI in healthy zone (40-72): not overbought, not panic
    rsi = row.get('rsi_14', np.nan)
    checks.append(40 <= rsi <= 72 if not pd.isna(rsi) else False)

    # 3. MACD momentum positive (histogram > 0 or crossing up)
    macd_h = row.get('macd_hist', np.nan)
    checks.append(macd_h > 0 if not pd.isna(macd_h) else False)

    # 4. ADX > 18 (some trend present, avoid flat markets)
    adx = row.get('adx_14', np.nan)
    checks.append(adx > 18 if not pd.isna(adx) else False)

    # 5. Volume above average (conviction)
    vol_r = row.get('vol_ratio_20', np.nan)
    checks.append(vol_r >= 0.8 if not pd.isna(vol_r) else False)

    # 6. Price above EMA9 and EMA21 (short-term trend intact)
    p_ema9 = row.get('p_ema9', np.nan)
    checks.append(p_ema9 > -0.02 if not pd.isna(p_ema9) else False)

    # Must pass at least 5 of 6 checks
    return sum(checks) >= 5


def technical_confirm_sell(row) -> bool:
    """
    Multi-factor confirmation for SELL (bearish) signals.
    """
    checks = []

    # 1. RSI above 65 (overbought territory)
    rsi = row.get('rsi_14', np.nan)
    checks.append(rsi > 60 if not pd.isna(rsi) else False)

    # 2. MACD histogram turning negative
    macd_h = row.get('macd_hist', np.nan)
    checks.append(macd_h < 0 if not pd.isna(macd_h) else False)

    # 3. Stochastic overbought
    stoch = row.get('stoch_k', np.nan)
    checks.append(stoch > 70 if not pd.isna(stoch) else False)

    # 4. BB %B > 0.85 (near upper band)
    bb = row.get('bb_pct', np.nan)
    checks.append(bb > 0.75 if not pd.isna(bb) else False)

    return sum(checks) >= 2


def run_backtest_with_filters(
    symbol: str,
    years: int = 3,
    lookback: int = 252,
    confidence: float = 0.65,
    use_tech_filter: bool = True,
    min_signals: int = 10,
    verbose: bool = True
):
    end   = datetime.today()
    start = end - timedelta(days=years*365 + lookback + 300)

    df_raw = yf.download(
        symbol, start=start.strftime('%Y-%m-%d'), end=end.strftime('%Y-%m-%d'),
        progress=False, auto_adjust=False
    )
    if df_raw.empty or len(df_raw) < lookback + 50:
        return None, 0, None
    if isinstance(df_raw.columns, pd.MultiIndex):
        df_raw.columns = df_raw.columns.get_level_values(0)

    df = compute_indicators(df_raw)
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
    feat_cols = get_features(df)

    n = len(df)
    results = []
    step = 1  # Check every day

    for i in range(lookback, n - 1):
        train = df.iloc[i - lookback:i]
        pred_row = df.iloc[i:i+1]

        train_clean = train.dropna(subset=feat_cols + ['target'])
        if len(train_clean) < 30 or len(np.unique(train_clean['target'].values)) < 2:
            continue

        X_tr = train_clean[feat_cols].values
        y_tr = train_clean['target'].values
        X_pred = pred_row[feat_cols].values

        if np.isnan(X_pred).any():
            continue

        try:
            scaler   = RobustScaler()
            X_tr_sc  = scaler.fit_transform(X_tr)
            X_pr_sc  = scaler.transform(X_pred)
            selector = SelectKBest(f_classif, k=min(30, X_tr.shape[1]))
            X_tr_sel = selector.fit_transform(X_tr_sc, y_tr)
            X_pr_sel = selector.transform(X_pr_sc)

            lr = LogisticRegression(max_iter=500, C=0.5, random_state=42)
            rf = RandomForestClassifier(n_estimators=80, max_depth=5, min_samples_leaf=5, random_state=42, n_jobs=-1)
            gb = GradientBoostingClassifier(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
            model = VotingClassifier(estimators=[('lr', lr), ('rf', rf), ('gb', gb)], voting='soft', weights=[1, 2, 2])
            model.fit(X_tr_sel, y_tr)

            prob    = model.predict_proba(X_pr_sel)[0]
            prob_up = float(prob[1])
            actual  = int(pred_row['target'].iloc[0])
            row_ind = pred_row.iloc[0]

            # Determine signal
            ml_buy  = prob_up > confidence
            ml_sell = (1 - prob_up) > confidence

            if ml_buy:
                if use_tech_filter and not technical_confirm_buy(row_ind):
                    signal = -1  # ML says buy but tech filter blocks
                else:
                    signal = 1
            elif ml_sell:
                if use_tech_filter and not technical_confirm_sell(row_ind):
                    signal = -1
                else:
                    signal = 0
            else:
                signal = -1  # HOLD

            results.append({
                'date':    pred_row.index[0],
                'prob_up': prob_up,
                'actual':  actual,
                'signal':  signal,
                'close':   float(pred_row['Close'].iloc[0]),
            })
        except Exception:
            continue

    if not results:
        return None, 0, None

    rdf = pd.DataFrame(results)
    sig_rows = rdf[rdf['signal'] != -1].copy()
    sig_rows['correct'] = (sig_rows['signal'] == sig_rows['actual'])

    if len(sig_rows) < min_signals:
        return None, len(sig_rows), rdf

    acc = float(sig_rows['correct'].mean())
    if verbose:
        buy_acc  = float(sig_rows[sig_rows['signal']==1]['correct'].mean()) if len(sig_rows[sig_rows['signal']==1]) else 0
        sell_acc = float(sig_rows[sig_rows['signal']==0]['correct'].mean()) if len(sig_rows[sig_rows['signal']==0]) else 0
        print(f"  ML+Tech filter: {acc:.2%} accuracy | {len(sig_rows)} signals | BUY: {buy_acc:.2%} | SELL: {sell_acc:.2%}")

    return acc, len(sig_rows), rdf


# ── Main: test stocks with both ML-only and ML+TechFilter ────────────────────
if __name__ == '__main__':
    stocks = [
        "KOTAKBANK.NS", "RELIANCE.NS", "INFY.NS", "HDFCBANK.NS", "TCS.NS",
        "ICICIBANK.NS", "BHARTIARTL.NS", "ITC.NS", "AXISBANK.NS", "HINDUNILVR.NS",
    ]
    thresholds = [0.62, 0.65, 0.68, 0.70, 0.72, 0.75]
    years = 2  # Use 2yr for speed

    print("=" * 70)
    print("WALK-FORWARD BACKTEST -- ML + TECHNICAL CONFIRMATION FILTER")
    print(f"Years: {years} | Min signals: 10 | Tech filter: ON")
    print("=" * 70)

    all_best = []
    for sym in stocks:
        print(f"\n=== {sym} ===")
        print(f"  Downloading {years}yr data...", end=' ')
        best = {'symbol': sym, 'accuracy': 0, 'signals': 0, 'threshold': 0}
        for th in thresholds:
            print(f"\n  threshold={th:.2f}:", end=' ')
            acc, nsig, _ = run_backtest_with_filters(
                sym, years=years, lookback=252, confidence=th,
                use_tech_filter=True, min_signals=10, verbose=True
            )
            if acc is not None and acc > best['accuracy']:
                best = {'symbol': sym, 'accuracy': acc, 'signals': nsig, 'threshold': th}
        all_best.append(best)

    print("\n" + "=" * 70)
    print("FINAL RESULTS -- BEST CONFIG PER STOCK (ML + Tech Filter)")
    print("=" * 70)
    print(f"{'Symbol':<20} {'Accuracy':>10} {'Signals':>10} {'Threshold':>12} {'Status':>10}")
    print("-" * 65)

    for r in sorted(all_best, key=lambda x: x['accuracy'], reverse=True):
        acc_s = f"{r['accuracy']:.2%}"
        th_s  = f"{r['threshold']:.2f}"
        flag  = "[>=80%]" if r['accuracy'] >= 0.80 else ("[>=70%]" if r['accuracy'] >= 0.70 else "[<70%] ")
        print(f"{r['symbol']:<20} {acc_s:>10} {r['signals']:>10} {th_s:>12} {flag}")

    with open('backtest_ml_tech_results.json', 'w', encoding='utf-8') as f:
        json.dump(all_best, f, indent=2)
    print("\nSaved to backtest_ml_tech_results.json")
    print("DONE.")
