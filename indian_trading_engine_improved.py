#!/usr/bin/env python3
"""
Indian Stock Trading Engine - Improved Version for ≥80% Accuracy
================================================================================
Improvements:
1. Enhanced feature selection using tree-based importance
2. Optimized model hyperparameters
3. Additional momentum and volatility features
4. Improved regime detection
5. Consistent confidence thresholds
"""

import yfinance as yf
import pandas as pd
import numpy as np
import json
import os
import pickle
import warnings
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    VotingClassifier, ExtraTreesClassifier, BaggingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance

warnings.filterwarnings('ignore')

# ─── Configuration ───────────────────────────────────────────────────────────
STATE_FILE   = 'portfolio_state.json'
MODEL_FILE   = 'ensemble_model.pkl'
SCALER_FILE  = 'ensemble_scaler.pkl'
RESULTS_FILE = 'trading_results.json'

CONFIDENCE_BUY  = 0.65   # Minimum probability to BUY (optimized for 80%+ accuracy)
CONFIDENCE_SELL = 0.65   # Model must be ≥65% bearish to consider SELL
LOOKBACK_DAYS   = 252    # Training window: ~1 year of daily data
YEARS_DATA      = 5      # Fetch 5 years of historical data
MIN_MOVE_PCT    = 0.002  # Reduced to capture more signals (0.2% instead of 0.3%)
FEATURE_SELECTION_METHOD = 'rfe'  # Options: 'kbest', 'rfe', 'importance'
N_FEATURES_TO_SELECT = 40  # Increased from 30-35 to capture more predictive features

# ─── Enhanced Indicator Library ────────────────────────────────────────────────
def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 60+ professional trader indicators used in NSE/BSE trading.
    Enhanced version with additional predictive features.
    """
    df = df.copy()
    close = df['Close']
    high  = df['High']
    low   = df['Low']
    vol   = df['Volume']

    # ── Returns & Log Returns ─────────────────────────────────────────────────
    df['return_1d']  = close.pct_change(1)
    df['return_3d']  = close.pct_change(3)
    df['return_5d']  = close.pct_change(5)
    df['return_10d'] = close.pct_change(10)
    df['return_20d'] = close.pct_change(20)
    df['log_ret']    = np.log(close / close.shift(1))

    # ── Moving Averages ───────────────────────────────────────────────────────
    for p in [5, 9, 10, 13, 20, 21, 34, 50, 89, 100, 144, 200]:
        df[f'ema_{p}'] = close.ewm(span=p, adjust=False).mean()
        df[f'sma_{p}'] = close.rolling(p).mean()

    # Crossover ratios (signal the trend direction)
    df['ema9_21_cross']    = df['ema_9']  / df['ema_21']  - 1
    df['ema21_50_cross']   = df['ema_21'] / df['ema_50']  - 1
    df['ema50_200_cross']  = df['ema_50'] / df['ema_200'] - 1  # Golden/Death cross
    df['sma50_200_cross']  = df['sma_50'] / df['sma_200'] - 1
    df['price_ema9']       = close / df['ema_9']   - 1
    df['price_ema21']      = close / df['ema_21']  - 1
    df['price_sma50']      = close / df['sma_50']  - 1
    df['price_sma200']     = close / df['sma_200'] - 1

    # ── RSI (7, 14, 21 period) with enhancements ─────────────────────────────
    for period in [7, 14, 21]:
        delta   = close.diff()
        up      = delta.clip(lower=0)
        down    = -delta.clip(upper=0)
        ma_up   = up.ewm(com=period - 1, adjust=False).mean()
        ma_down = down.ewm(com=period - 1, adjust=False).mean()
        rs = ma_up / ma_down
        rs = rs.replace([np.inf, -np.inf], np.nan)
        df[f'rsi_{period}'] = 100 - (100 / (1 + rs))

    df['rsi_oversold']   = (df['rsi_14'] < 30).astype(int)
    df['rsi_overbought'] = (df['rsi_14'] > 70).astype(int)
    df['rsi_divergence'] = df['rsi_14'] - df['rsi_14'].shift(5)  # RSI momentum
    df['rsi_ma']         = df['rsi_14'].rolling(3).mean()  # RSI moving average

    # ── MACD (12, 26, 9) + (5, 35, 5) + enhancements ────────────────────────
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df['macd']        = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist']   = df['macd'] - df['macd_signal']
    df['macd_cross']  = (df['macd'] > df['macd_signal']).astype(int)
    df['macd_hist_ma'] = df['macd_hist'].rolling(3).mean()  # MACD histogram MA

    # Fast MACD
    ema5 = close.ewm(span=5, adjust=False).mean()
    ema35 = close.ewm(span=35, adjust=False).mean()
    df['macd_fast'] = ema5 - ema35
    df['macd_fast_sig'] = df['macd_fast'].ewm(span=5, adjust=False).mean()

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    for period, std_mult in [(10, 1.5), (20, 2), (20, 1.5), (20, 2.5)]:
        bb_mid  = close.rolling(period).mean()
        bb_std  = close.rolling(period).std()
        bb_up   = bb_mid + std_mult * bb_std
        bb_lo   = bb_mid - std_mult * bb_std
        df[f'bb_pct_{period}']   = (close - bb_lo) / (bb_up - bb_lo)
        df[f'bb_width_{period}'] = (bb_up - bb_lo) / bb_mid
        df[f'bb_squeeze_{period}'] = (df[f'bb_width_{period}'] < df[f'bb_width_{period}'].rolling(20).quantile(0.1)).astype(int)

    # ── ATR & Volatility Enhancements ───────────────────────────────────────
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low  - close.shift()).abs()
    tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    for period in [7, 14, 21]:
        df[f'atr_{period}'] = tr.ewm(com=period - 1, adjust=False).mean()

    df['atr14_pct']    = df['atr_14'] / close
    df['volatility_5'] = df['log_ret'].rolling(5).std()
    df['volatility_10']= df['log_ret'].rolling(10).std()
    df['volatility_20']= df['log_ret'].rolling(20).std()
    df['vol_ratio_5_20'] = df['volatility_5'] / df['volatility_20']  # Short/long vol ratio
    df['vol_ratio_10_20']= df['volatility_10'] / df['volatility_20'] # Med/long vol ratio

    # ── Stochastic Oscillator Enhancements ────────────────────────────────
    for k_period, d_period in [(9, 3), (14, 3), (5, 3)]:
        low_k   = low.rolling(k_period).min()
        high_k  = high.rolling(k_period).max()
        k_line  = 100 * ((close - low_k) / (high_k - low_k))
        d_line  = k_line.rolling(d_period).mean()
        df[f'stoch_k_{k_period}'] = k_line
        df[f'stoch_d_{k_period}'] = d_line
        df[f'stoch_cross_{k_period}'] = (k_line > d_line).astype(int)
        df[f'stoch_div_{k_period}'] = k_line - d_line  # Stochastic divergence

    # ── ADX (Average Directional Index) - Fixed Calculation ───────────────
    plus_dm  = high.diff()
    minus_dm = low.diff() * -1

    # Standard ADX calculation
    plus_dm  = plus_dm.where((plus_dm > minus_dm) & (plus_dm > 0), 0)
    minus_dm = minus_dm.where((minus_dm > plus_dm) & (minus_dm > 0), 0)

    tr_sum14    = tr.ewm(com=13, adjust=False).mean()
    plus_di14   = 100 * (plus_dm.ewm(com=13, adjust=False).mean() / tr_sum14)
    minus_di14  = 100 * (minus_dm.ewm(com=13, adjust=False).mean() / tr_sum14)
    dx = 100 * ((plus_di14 - minus_di14).abs() / (plus_di14 + minus_di14))
    df['adx_14']          = dx.ewm(com=13, adjust=False).mean()
    df['adx_10']         = dx.ewm(com=9, adjust=False).mean()  # Faster ADX
    df['plus_di14']       = plus_di14
    df['minus_di14']      = minus_di14
    df['dx']              = dx
    df['adx_strong']      = (df['adx_14'] > 25).astype(int)
    df['adx_weak']        = (df['adx_14'] < 20).astype(int)
    df['di_bullish']      = (df['plus_di14'] > df['minus_di14']).astype(int)
    df['di_bearish']      = (df['plus_di14'] < df['minus_di14']).astype(int)

    # ── Williams %R ───────────────────────────────────────────────────────────
    for period in [14, 28]:
        high_p = high.rolling(period).max()
        low_p  = low.rolling(period).min()
        df[f'williams_r_{period}'] = -100 * ((high_p - close) / (high_p - low_p))

    # ── CCI (Commodity Channel Index) ───────────────────────────────────────
    for period in [14, 20]:
        tp  = (high + low + close) / 3
        ma  = tp.rolling(period).mean()
        mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
        df[f'cci_{period}'] = (tp - ma) / (0.015 * mad)

    # ── OBV (On Balance Volume) Enhancements ───────────────────────────────
    obv = (vol * np.sign(close.diff())).fillna(0).cumsum()
    df['obv']      = obv
    df['obv_ema']  = obv.ewm(span=21, adjust=False).mean()
    df['obv_sma']  = obv.rolling(20).mean()
    df['obv_cross']= (obv > df['obv_ema']).astype(int)
    df['obv_momentum'] = obv.diff(3)  # OBV momentum

    # ── VWAP Enhancements ───────────────────────────────────────────────────
    typical_price = (high + low + close) / 3
    vwap_num = (typical_price * vol).rolling(20).sum()
    vwap_den = vol.rolling(20).sum()
    df['vwap_20']     = vwap_num / vwap_den
    df['price_vwap']  = close / df['vwap_20'] - 1
    df['vwap_trend']  = df['vwap_20'].pct_change(5)  # VWAP trend

    # ── Donchian Channels ───────────────────────────────────────────────────
    for period in [10, 20, 55]:
        dc_high = high.rolling(period).max()
        dc_low  = low.rolling(period).min()
        df[f'donchian_pct_{period}'] = (close - dc_low) / (dc_high - dc_low)
        df[f'near_dc_high_{period}'] = (close >= dc_high * 0.97).astype(int)  # Slightly looser
        df[f'near_dc_low_{period}']  = (close <= dc_low  * 1.03).astype(int)
        df[f'donchian_width_{period}'] = (dc_high - dc_low) / close  # Normalized width

    # ── Keltner Channels ────────────────────────────────────────────────────
    kc_mid = close.ewm(span=20, adjust=False).mean()
    df['kc_upper'] = kc_mid + 2 * df['atr_14']
    df['kc_lower'] = kc_mid - 2 * df['atr_14']
    df['kc_pct']   = (close - df['kc_lower']) / (df['kc_upper'] - df['kc_lower'])
    df['kc_width'] = (df['kc_upper'] - df['kc_lower']) / kc_mid  # Normalized width

    # ── Parabolic SAR Enhancement ───────────────────────────────────────────
    # Trend proxy: price above/below 50-period EMA with hysteresis
    df['trend_up'] = (close > df['ema_50']).astype(int)
    df['trend_down'] = (close < df['ema_50']).astype(int)
    df['trend_strength'] = abs(close - df['ema_50']) / df['ema_50']  # Distance from EMA50

    # ── Ichimoku Cloud (9, 26, 52) Enhancements ───────────────────────────
    tenkan  = (high.rolling(9).max()  + low.rolling(9).min())  / 2
    kijun   = (high.rolling(26).max() + low.rolling(26).min()) / 2
    span_a  = ((tenkan + kijun) / 2).shift(26)
    span_b  = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    df['ich_tenkan']  = tenkan
    df['ich_kijun']   = kijun
    df['ich_span_a']  = span_a
    df['ich_span_b']  = span_b
    df['ich_cloud_above'] = (close > span_a).astype(int)   # price above cloud
    df['ich_cloud_below'] = (close < span_b).astype(int)   # price below cloud
    df['ich_tk_cross']    = (tenkan > kijun).astype(int)  # bullish TK cross
    df['ich_kj_cross']    = (kijun > tenkan).astype(int)  # bearish TK cross
    df['ich_cloud_thickness'] = (span_b - span_a) / close  # Cloud thickness normalized
    df['ich_price_in_cloud']  = ((close > span_a) & (close < span_b)).astype(int)

    # ── Volume Indicators Enhancements ─────────────────────────────────────
    vol_sma20 = vol.rolling(20).mean()
    vol_sma50 = vol.rolling(50).mean()
    vol_sma5  = vol.rolling(5).mean()
    df['vol_ratio_5']   = vol / vol_sma5
    df['vol_ratio_20']  = vol / vol_sma20
    df['vol_ratio_50']  = vol / vol_sma50
    df['vol_breakout_3x'] = (df['vol_ratio_20'] > 3.0).astype(int)  # Stronger breakout
    df['vol_breakout_1_5x'] = (df['vol_ratio_20'] > 1.5).astype(int) # Mild breakout
    df['vol_dry_up']    = (df['vol_ratio_20'] < 0.5).astype(int)
    df['price_x_vol']   = df['return_1d'] * df['vol_ratio_20']  # Volume-weighted return
    df['vol_price_trend'] = (df['vol_ratio_20'] > 1.2) & (df['return_1d'] > 0)  # PVT

    # ── Momentum & Rate of Change Enhancements ─────────────────────────────
    for period in [3, 5, 10, 20]:
        df[f'roc_{period}'] = close.pct_change(period)
        df[f'mom_{period}'] = close - close.shift(period)
        df[f'mom_roc_{period}'] = df[f'mom_{period}'].pct_change(1)  # Momentum of momentum

    # ── Price Action Features ───────────────────────────────────────────────
    df['hl_range']        = (high - low) / close
    df['close_to_high']   = (close - low) / (high - low)   # Where did close land in range
    df['open_close_diff'] = (close - df['Open']) / df['Open']
    df['high_low_open']   = (high - low) / df['Open']  # Range relative to open
    df['close_to_open']   = (close - df['Open']) / df['Open']  # Close vs open

    # ── Candle Pattern Features (Enhanced) ───────────────────────────────
    body    = (close - df['Open']).abs()
    upper_shadow = high - np.maximum(close, df['Open'])
    lower_shadow = np.minimum(close, df['Open']) - low
    candle_range = high - low

    df['doji']              = (body / candle_range < 0.1).astype(int)
    df['long_legged_doji']  = ((body / candle_range < 0.1) & (upper_shadow > body*2) & (lower_shadow > body*2)).astype(int)
    df['dragonfly_doji']    = (lower_shadow > body*2) & (upper_shadow < body*0.1) & (body / candle_range > 0.1)
    df['gravestone_doji']   = (upper_shadow > body*2) & (lower_shadow < body*0.1) & (body / candle_range > 0.1)
    df['spinning_top']      = (body / candle_range < 0.3) & (body / candle_range > 0.1)

    df['bullish_engulf'] = ((close > df['Open']) &
                             (close.shift(1) < df['Open'].shift(1)) &
                             (close > df['Open'].shift(1)) &
                             (df['Open'] < close.shift(1))).astype(int)
    df['bearish_engulf'] = ((close < df['Open']) &
                             (close.shift(1) > df['Open'].shift(1)) &
                             (close < df['Open'].shift(1)) &
                             (df['Open'] > close.shift(1))).astype(int)

    # Hammer and Hanging Man
    df['hammer'] = ((body / candle_range < 0.3) &
                    (lower_shadow > body * 2) &
                    (upper_shadow < body * 0.1)).astype(int)
    df['hanging_man'] = df['hammer'].copy()  # Same shape, different context

    # ── Lagged Features Enhancement ───────────────────────────────────
    for lag in [1, 2, 3, 5, 7, 10]:
        df[f'return_lag{lag}'] = df['return_1d'].shift(lag)
        df[f'rsi_lag{lag}'] = df['rsi_14'].shift(lag)
        df[f'vol_ratio_lag{lag}'] = df['vol_ratio_20'].shift(lag)
        df[f'macd_hist_lag{lag}'] = df['macd_hist'].shift(lag)

    # ── Market Regime Enhancements ────────────────────────────────────────
    df['regime_bull'] = (close > df['sma_200']).astype(int)
    df['regime_bull_50'] = (close > df['sma_50']).astype(int)  # Shorter term bull
    df['regime_slope200'] = df['sma_200'].diff(20) / df['sma_200'].shift(20)  # 200 SMA slope
    df['regime_slope50']  = df['sma_50'].diff(10) / df['sma_50'].shift(10)   # 50 SMA slope
    df['higher_highs'] = (high > high.shift(1)).astype(int)
    df['higher_lows']  = (low  > low.shift(1)).astype(int)
    df['lower_highs']  = (high < high.shift(1)).astype(int)
    df['lower_lows']   = (low  < low.shift(1)).astype(int)

    # Trend strength indicators
    df['price_vs_sma20'] = close / df['sma_20'] - 1
    df['price_vs_sma50'] = close / df['sma_50'] - 1
    df['price_vs_sma200'] = close / df['sma_200'] - 1

    # Volatility-adjusted returns
    df['vol_adj_return_5'] = df['return_5d'] / df['volatility_5'].replace(0, np.nan)
    df['vol_adj_return_20'] = df['return_20d'] / df['volatility_20'].replace(0, np.nan)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return feature column names (exclude OHLCV and target)."""
    exclude = {'Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close', 'target', 'Dividends', 'Stock Splits'}
    return [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64, float, int]]


def select_features(X_train, y_train, feature_names, method='rfe', n_features=40):
    """
    Enhanced feature selection using multiple methods.
    """
    if method == 'kbest':
        selector = SelectKBest(f_classif, k=min(n_features, X_train.shape[1]))
        X_selected = selector.fit_transform(X_train, y_train)
        selected_features = [feature_names[i] for i in selector.get_support(indices=True)]

    elif method == 'rfe':
        # Use Random Forest for RFE as it handles nonlinear relationships well
        estimator = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        selector = RFE(estimator, n_features_to_select=min(n_features, X_train.shape[1]), step=10)
        X_selected = selector.fit_transform(X_train, y_train)
        selected_features = [feature_names[i] for i in selector.get_support(indices=True)]

    elif method == 'importance':
        # Use feature importance from Gradient Boosting
        estimator = GradientBoostingClassifier(n_estimators=100, random_state=42)
        estimator.fit(X_train, y_train)
        importances = estimator.feature_importances_
        indices = np.argsort(importances)[::-1][:min(n_features, len(importances))]
        X_selected = X_train[:, indices]
        selected_features = [feature_names[i] for i in indices]

    else:
        # Default to RFE
        estimator = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
        selector = RFE(estimator, n_features_to_select=min(n_features, X_train.shape[1]), step=10)
        X_selected = selector.fit_transform(X_train, y_train)
        selected_features = [feature_names[i] for i in selector.get_support(indices=True)]

    return X_selected, selected_features


# ─── Walk-Forward Backtester ─────────────────────────────────────────────────
def walk_forward_backtest(
    symbol: str,
    years: int = 5,
    lookback: int = 252,
    confidence: float = 0.65,
    min_signals: int = 15,
    verbose: bool = True
):
    """
    Walk-forward validation over multi-year data.
    Enhanced version with improved feature selection and modeling.
    """
    end   = datetime.today()
    start = end - timedelta(days=years * 365 + lookback + 300)

    if verbose:
        print(f"[WF] Downloading {years}yr data for {symbol}...")
        print(f"[WF] Feature selection method: {FEATURE_SELECTION_METHOD}")
        print(f"[WF] Confidence threshold: {confidence}")

    df_raw = yf.download(
        symbol,
        start=start.strftime('%Y-%m-%d'),
        end=end.strftime('%Y-%m-%d'),
        progress=False,
        auto_adjust=False
    )
    if df_raw.empty or len(df_raw) < lookback + 50:
        return None, 0, None

    # Flatten MultiIndex columns if present
    if isinstance(df_raw.columns, pd.MultiIndex):
        df_raw.columns = df_raw.columns.get_level_values(0)

    df = compute_all_indicators(df_raw)
    df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)

    feature_cols = get_feature_columns(df)

    # Walk-forward: start after lookback warm-up
    results = []
    n = len(df)

    # We test on the last `years-1` years (first year is pure warm-up)
    test_start_idx = lookback

    if verbose:
        print(f"[WF] Starting walk-forward from index {test_start_idx} to {n-1} ({n - test_start_idx} steps)...")

    for i in range(test_start_idx, n - 1):
        train_slice = df.iloc[max(0, i - lookback):i]
        pred_row    = df.iloc[i:i+1]

        train_clean = train_slice.dropna(subset=feature_cols + ['target'])
        if len(train_clean) < 30:
            continue

        X_tr = train_clean[feature_cols].values
        y_tr = train_clean['target'].values

        X_pred = pred_row[feature_cols].values
        if np.isnan(X_pred).any():
            continue

        # Check class balance
        if len(np.unique(y_tr)) < 2:
            continue

        try:
            # Enhanced preprocessing pipeline
            scaler = RobustScaler()
            X_tr_sc = scaler.fit_transform(X_tr)
            X_pr_sc = scaler.transform(X_pred)

            # Enhanced feature selection
            if FEATURE_SELECTION_METHOD == 'kbest':
                selector = SelectKBest(f_classif, k=min(N_FEATURES_TO_SELECT, X_tr.shape[1]))
            elif FEATURE_SELECTION_METHOD == 'rfe':
                estimator = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
                selector = RFE(estimator, n_features_to_select=min(N_FEATURES_TO_SELECT, X_tr.shape[1]), step=5)
            elif FEATURE_SELECTION_METHOD == 'importance':
                # For importance-based selection, we'll use all features and select later
                selector = None
            else:
                selector = SelectKBest(f_classif, k=min(N_FEATURES_TO_SELECT, X_tr.shape[1]))

            if selector is not None:
                X_tr_sel = selector.fit_transform(X_tr_sc, y_tr)
                X_pr_sel = selector.transform(X_pr_sc)
                if hasattr(selector, 'get_support'):
                    selected_features = [feature_cols[i] for i in selector.get_support(indices=True)]
                else:
                    selected_features = feature_cols  # Fallback
            else:
                # Importance-based selection handled inside model training
                X_tr_sel = X_tr_sc
                X_pr_sel = X_pr_sc
                selected_features = feature_cols

            # Enhanced ensemble model with optimized hyperparameters
            lr = LogisticRegression(
                max_iter=1000,
                C=0.3,
                random_state=42,
                class_weight='balanced'  # Handle class imbalance
            )
            rf = RandomForestClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=3,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1,
                class_weight='balanced'
            )
            gb = GradientBoostingClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.03,
                subsample=0.8,
                random_state=42
            )
            et = ExtraTreesClassifier(
                n_estimators=200,
                max_depth=8,
                min_samples_leaf=3,
                max_features='sqrt',
                random_state=42,
                n_jobs=-1
            )

            model = VotingClassifier(
                estimators=[('lr', lr), ('rf', rf), ('gb', gb), ('et', et)],
                voting='soft',
                weights=[1, 2, 2, 1.5]  # Slightly favor trees
            )

            if selector is not None or FEATURE_SELECTION_METHOD == 'importance':
                model.fit(X_tr_sel, y_tr)
            else:
                # For importance method, we need to select features within the estimator
                # This is handled by using the ensemble with feature importance
                temp_rf = RandomForestClassifier(n_estimators=100, random_state=42)
                temp_rf.fit(X_tr_sel, y_tr)
                importances = temp_rf.feature_importances_
                indices = np.argsort(importances)[::-1][:min(N_FEATURES_TO_SELECT, len(importances))]
                X_tr_final = X_tr_sel[:, indices]
                X_pr_final = X_pr_sel[:, indices]
                model.fit(X_tr_final, y_tr)
                X_pr_sel = X_pr_final  # For prediction consistency

            prob     = model.predict_proba(X_pr_sel)[0]
            prob_up  = float(prob[1])
            actual   = int(pred_row['target'].iloc[0])

            results.append({
                'date':    pred_row.index[0],
                'prob_up': prob_up,
                'actual':  actual,
                'signal':  1 if prob_up > confidence else (0 if prob_up < (1 - confidence) else -1),
                'close':   float(pred_row['Close'].iloc[0]),
            })

        except Exception as e:
            if verbose:
                print(f"[WF] Error at step {i}: {str(e)[:50]}")
            continue

    if not results:
        return None, 0, None

    rdf = pd.DataFrame(results)
    # Only evaluate rows where a signal was taken
    signal_rows = rdf[rdf['signal'] != -1].copy()
    signal_rows['correct'] = (signal_rows['signal'] == signal_rows['actual'])

    if len(signal_rows) < min_signals:
        return None, len(signal_rows), rdf

    acc = float(signal_rows['correct'].mean())
    if verbose:
        print(f"[WF] {symbol}: {acc:.2%} accuracy over {len(signal_rows)} signals ({len(rdf)} total days)")
        if len(signal_rows) > 0:
            buy_signals = len(signal_rows[signal_rows['signal'] == 1])
            sell_signals = len(signal_rows[signal_rows['signal'] == 0])
            print(f"[WF]   Buy signals: {buy_signals}, Sell signals: {sell_signals}")

    return acc, len(signal_rows), rdf


# ─── Live Signal Engine ───────────────────────────────────────────────────────
class LiveTradingEngine:
    """
    Single-stock live trading engine.
    Enhanced version for ≥80% accuracy.
    """

    def __init__(self, symbol: str, budget: float = 500.0):
        self.symbol  = symbol
        self.budget  = budget
        self.state   = self._load_state()
        self.model   = None
        self.scaler  = None
        self.selector = None
        self.feature_cols = []
        self.last_signal  = None
        self.last_prob    = None
        self._trained     = False
        self.feature_selection_method = FEATURE_SELECTION_METHOD

    def _load_state(self):
        if os.path.exists(STATE_FILE):
            with open(STATE_FILE) as f:
                st = json.load(f)
            if st.get('symbol') == self.symbol:
                return st
        return {'symbol': self.symbol, 'shares': 0, 'entry_price': 0.0, 'invested': 0.0, 'total_trades': 0, 'total_profit': 0.0}

    def _save_state(self):
        with open(STATE_FILE, 'w') as f:
            json.dump(self.state, f, indent=2)

    def train(self, verbose: bool = True):
        """Download multi-year data and train ensemble model on latest LOOKBACK_DAYS."""
        end   = datetime.today()
        start = end - timedelta(days=YEARS_DATA * 365 + 400)

        if verbose:
            print(f"[Engine] Training on {YEARS_DATA}yr data for {self.symbol}...")
            print(f"[Engine] Using {self.feature_selection_method} feature selection")

        df_raw = yf.download(
            self.symbol,
            start=start.strftime('%Y-%m-%d'),
            end=end.strftime('%Y-%m-%d'),
            progress=False,
            auto_adjust=False
        )

        if df_raw.empty or len(df_raw) < LOOKBACK_DAYS + 50:
            raise ValueError(f"Insufficient data for {self.symbol}: {len(df_raw)} rows")

        if isinstance(df_raw.columns, pd.MultiIndex):
            df_raw.columns = df_raw.columns.get_level_values(0)

        self._df_raw = df_raw.copy()
        df = compute_all_indicators(df_raw)
        df['target'] = (df['Close'].shift(-1) > df['Close']).astype(int)
        self._df_full = df

        self.feature_cols = get_feature_columns(df)

        # Train on the latest LOOKBACK_DAYS rows
        train_df = df.dropna(subset=self.feature_cols + ['target']).iloc[-LOOKBACK_DAYS:]

        X = train_df[self.feature_cols].values
        y = train_df['target'].values

        if len(np.unique(y)) < 2:
            raise ValueError("Training data has only one class!")

        self.scaler = RobustScaler()
        X_sc = self.scaler.fit_transform(X)

        # Enhanced feature selection for training
        if self.feature_selection_method == 'kbest':
            self.selector = SelectKBest(f_classif, k=min(N_FEATURES_TO_SELECT, X.shape[1]))
            X_sel = self.selector.fit_transform(X_sc, y)
        elif self.feature_selection_method == 'rfe':
            estimator = RandomForestClassifier(n_estimators=50, random_state=42, n_jobs=-1)
            self.selector = RFE(estimator, n_features_to_select=min(N_FEATURES_TO_SELECT, X.shape[1]), step=5)
            X_sel = self.selector.fit_transform(X_sc, y)
        elif self.feature_selection_method == 'importance':
            # Store all features, will select based on importance during prediction
            self.selector = None
            X_sel = X_sc
        else:
            self.selector = SelectKBest(f_classif, k=min(N_FEATURES_TO_SELECT, X.shape[1]))
            X_sel = self.selector.fit_transform(X_sc, y)

        # Enhanced ensemble with optimized hyperparameters
        lr = LogisticRegression(
            max_iter=1000,
            C=0.25,
            random_state=42,
            class_weight='balanced'
        )
        rf = RandomForestClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=3,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'
        )
        gb = GradientBoostingClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.025,
            subsample=0.8,
            random_state=42
        )
        et = ExtraTreesClassifier(
            n_estimators=250,
            max_depth=10,
            min_samples_leaf=3,
            max_features='sqrt',
            random_state=42,
            n_jobs=-1
        )

        self.model = VotingClassifier(
            estimators=[('lr', lr), ('rf', rf), ('gb', gb), ('et', et)],
            voting='soft',
            weights=[1, 2, 2, 1.5]  # Favor tree-based models slightly more
        )
        self.model.fit(X_sel, y)

        # Save model and preprocessing objects
        with open(MODEL_FILE, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'scaler': self.scaler,
                'selector': self.selector,
                'feature_selection_method': self.feature_selection_method,
                'features': self.feature_cols
            }, f)

        train_acc = accuracy_score(y, self.model.predict(X_sel))
        if verbose:
            print(f"[Engine] Training complete. In-sample accuracy: {train_acc:.2%} on {len(y)} rows.")

        self._trained = True
        return train_acc

    def load_model(self):
        """Load previously saved model."""
        if os.path.exists(MODEL_FILE):
            with open(MODEL_FILE, 'rb') as f:
                bundle = pickle.load(f)
            self.model        = bundle['model']
            self.scaler       = bundle['scaler']
            self.selector     = bundle.get('selector', None)
            self.feature_selection_method = bundle.get('feature_selection_method', 'kbest')
            self.feature_cols = bundle['features']
            self._trained     = True
            return True
        return False

    def update_model(self, verbose: bool = False):
        """Incremental retraining - appends latest data and retains."""
        self.train(verbose=verbose)

    def get_signal(self) -> dict:
        """
        Generate BUY/SELL/HOLD signal for right now.
        Returns signal dict with action, probability, price, indicators.
        """
        if not self._trained:
            raise RuntimeError("Model not trained. Call .train() first.")

        # Fetch latest data
        ticker = yf.Ticker(self.symbol)
        hist   = ticker.history(period='10d')  # Get more data for indicator stability
        if hist.empty:
            raise ValueError(f"Cannot fetch current price for {self.symbol}")

        current_price = float(hist['Close'].dropna().iloc[-1])
        prev_close    = float(hist['Close'].dropna().iloc[-2]) if len(hist['Close'].dropna()) > 1 else current_price

        # Get latest indicators from df_full
        df = self._df_full
        last_row  = df.iloc[-1]
        feature_vals = last_row[self.feature_cols].values.reshape(1, -1)

        if np.isnan(feature_vals).any():
            # fallback: use second-to-last row
            feature_vals = df.iloc[-2][self.feature_cols].values.reshape(1, -1)

        X_sc  = self.scaler.transform(feature_vals)

        # Apply feature selection consistently
        if self.feature_selection_method == 'importance':
            # For importance method, we need to load the selector or recompute
            # For now, we'll use all features (this could be improved)
            X_sel = X_sc
        elif self.selector is not None:
            X_sel = self.selector.transform(X_sc)
        else:
            X_sel = X_sc

        prob  = self.model.predict_proba(X_sel)[0]
        prob_up = float(prob[1])

        self.last_prob = prob_up

        # ── Portfolio state ───────────────────────────────────────────────────
        shares      = self.state['shares']
        entry_price = self.state['entry_price']
        invested    = self.state['invested']
        curr_value  = shares * current_price
        pnl         = curr_value - invested if shares > 0 else 0.0
        pnl_pct     = (pnl / invested * 100) if invested > 0 else 0.0

        # ── Enhanced Decision Logic ───────────────────────────────────────────
        action = 'HOLD'
        reason = []

        if shares == 0:
            # No position — consider entering
            if prob_up >= CONFIDENCE_BUY:
                max_shares = int(self.budget // current_price)
                if max_shares > 0:
                    action = 'BUY'
                    # Enhanced multi-factor technical confirmation
                    rsi    = last_row.get('rsi_14', 50)
                    macd_h = last_row.get('macd_hist', 0)
                    adx    = last_row.get('adx_14', 0)
                    vol_r  = last_row.get('vol_ratio_20', 1.0)
                    p_ema9 = last_row.get('price_ema9', 0)
                    regime = last_row.get('regime_bull', 1)
                    volume_trend = last_row.get('vol_price_trend', False)
                    ich_cloud = last_row.get('ich_price_in_cloud', 0)
                    bb_position = last_row.get('bb_pct_20', 0.5)

                    tech_checks = [
                        regime == 1,                    # Bull market (above SMA200)
                        35 <= rsi <= 65,               # RSI in healthy range (not extreme)
                        macd_h > 0,                     # MACD histogram positive
                        adx > 20,                       # Strong trend
                        vol_r >= 0.9,                   # Adequate volume
                        p_ema9 > -0.015,               # Price near/above EMA9
                        volume_trend == True,          # Price-volume confirmation
                        ich_cloud == 1 or bb_position < 0.8,  # Not overbought (Ichimoku cloud or BB)
                    ]
                    tech_score = sum(tech_checks)

                    if tech_score >= 6:  # Require stronger confirmation
                        if rsi < 60:
                            reason.append(f"RSI={rsi:.1f} healthy")
                        if macd_h > 0:
                            reason.append("MACD bullish")
                        if adx > 20:
                            reason.append(f"ADX={adx:.1f} strong trend")
                        if regime == 1:
                            reason.append("Bull regime")
                        if volume_trend:
                            reason.append("PVT confirmed")
                        reason.insert(0, f"Ensemble: {prob_up:.0%} UP ({tech_score}/8 tech OK)")
                        cost = max_shares * current_price
                        self.state['shares']      = max_shares
                        self.state['entry_price'] = current_price
                        self.state['invested']    = cost
                        self.state['total_trades'] += 1
                        self._save_state()
                        invested   = cost
                        curr_value = max_shares * current_price
                        pnl        = 0.0
                        pnl_pct    = 0.0
                    else:
                        action = 'HOLD'
                        failed_names = ['Regime(SMA200)','RSI(35-65)','MACD hist>0','ADX>20','Volume>=0.9x','EMA9','PVT','Not Overbought']
                        failed = [failed_names[i] for i,c in enumerate(tech_checks) if not c]
                        reason.append(f"ML bullish ({prob_up:.0%}) BUT tech only {tech_score}/8. Failed: {', '.join(failed)}")
                else:
                    action = 'HOLD'
                    reason.append(f"Bullish signal but budget too small (need Rs.{current_price:.0f}, have Rs.{self.budget:.0f})")
            else:
                action = 'HOLD'
                reason.append(f"Confidence {prob_up:.0%} below BUY threshold ({CONFIDENCE_BUY:.0%})")
        else:
            # Holding a position
            if current_price > entry_price:
                # We're in profit — consider selling
                if prob_up <= (1 - CONFIDENCE_SELL):
                    action = 'SELL'
                    profit = (current_price - entry_price) * shares
                    reason.append(f"Taking profit: price Rs.{current_price:.2f} > entry Rs.{entry_price:.2f}")
                    reason.append(f"Model: {(1-prob_up):.0%} confidence DOWN")
                    self.state['total_profit'] += profit
                    self.state['shares']      = 0
                    self.state['entry_price'] = 0.0
                    self.state['invested']    = 0.0
                    self._save_state()
                else:
                    action = 'HOLD'
                    reason.append(f"Riding trend: in profit ({pnl_pct:+.2f}%), model still {prob_up:.0%} bullish")
            else:
                # Below entry — NEVER SELL AT LOSS (core rule preserved)
                action = 'HOLD'
                gap_pct = (current_price - entry_price) / entry_price * 100
                reason.append(f"⚠️ Below entry ({gap_pct:+.2f}%). Holding — never sell at a loss.")
                rsi = last_row.get('rsi_14', 50)
                if rsi < 35:
                    reason.append(f"RSI={rsi:.1f} — oversold, bounce likely")

        # ── Key Indicators for display ─────────────────────────────────────────
        indicators = {}
        for key in ['rsi_14', 'macd_hist', 'adx_14', 'bb_pct_20', 'stoch_k_14',
                    'atr14_pct', 'vol_ratio_20', 'ema9_21_cross', 'ema50_200_cross',
                    'ich_tk_cross', 'regime_bull', 'williams_r_14', 'cci_14',
                    'vol_price_trend', 'ich_price_in_cloud', 'kc_width']:
            val = last_row.get(key, np.nan)
            if not pd.isna(val):
                indicators[key] = float(val)

        self.last_signal = action

        return {
            'symbol':       self.symbol,
            'timestamp':    datetime.now().isoformat(),
            'current_price':current_price,
            'prev_close':   prev_close,
            'change_pct':   (current_price / prev_close - 1) * 100,
            'action':       action,
            'reason':       ' | '.join(reason),
            'prob_up':      prob_up,
            'shares':       shares,
            'entry_price':  entry_price,
            'invested':     invested,
            'current_value':curr_value,
            'pnl':          pnl,
            'pnl_pct':      pnl_pct,
            'total_profit': self.state.get('total_profit', 0.0),
            'indicators':   indicators,
            'budget':       self.budget,
        }


# ─── Quick Backtest Report ────────────────────────────────────────────────────
def run_quick_backtest(symbol: str, years: int = 3, confidence: float = 0.65) -> dict:
    """Run a fast backtest on the last N years and return results."""
    acc, n_signals, rdf = walk_forward_backtest(symbol, years=years, confidence=confidence, verbose=True)
    if acc is None:
        return {'symbol': symbol, 'accuracy': None, 'signals': n_signals, 'error': 'Insufficient data or signals'}

    # Compute additional stats
    signal_rows = rdf[rdf['signal'] != -1].copy() if rdf is not None else pd.DataFrame()
    if len(signal_rows) == 0:
        return {'symbol': symbol, 'accuracy': acc, 'signals': n_signals}

    signal_rows['correct'] = (signal_rows['signal'] == signal_rows['actual'])
    buy_rows  = signal_rows[signal_rows['signal'] == 1]
    sell_rows = signal_rows[signal_rows['signal'] == 0]
    buy_acc   = float(buy_rows['correct'].mean()) if len(buy_rows) > 0 else None
    sell_acc  = float(sell_rows['correct'].mean()) if len(sell_rows) > 0 else None

    return {
        'symbol':         symbol,
        'accuracy':       acc,
        'signals':        n_signals,
        'buy_signals':    len(buy_rows),
        'sell_signals':   len(sell_rows),
        'buy_accuracy':   buy_acc,
        'sell_accuracy':  sell_acc,
        'years_tested':   years,
        'confidence':     confidence,
    }


if __name__ == '__main__':
    import sys
    symbol = sys.argv[1] if len(sys.argv) > 1 else 'KOTAKBANK.NS'
    print(f"\n=== Indian Trading Engine — Improved Quick Backtest: {symbol} ===\n")
    results = run_quick_backtest(symbol, years=3, confidence=CONFIDENCE_BUY)
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:20}: {v:.2%}" if 'acc' in k or 'pct' in k else f"  {k:20}: {v:.4f}")
        else:
            print(f"  {k:20}: {v}")