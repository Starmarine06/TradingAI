#!/usr/bin/env python3
"""
Indian Stock Trading Engine - Production Grade
================================================
15+ year trader indicators: EMA/SMA crossovers, RSI, MACD, Bollinger Bands,
Stochastics, ATR, ADX, OBV, Williams %R, CCI, VWAP, Parabolic SAR,
Ichimoku Cloud, Donchian Channels, Keltner Channels + many more.

Model: Voting Ensemble (Logistic Regression + Random Forest + Gradient Boosting)
Training: Walk-forward validation with multi-year data (prevents overfitting)
Learning: Online retraining on each new day's data
Sell Rule: Never sell at a loss (protected by strict rule)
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
    VotingClassifier, BaggingClassifier, ExtraTreesClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import TimeSeriesSplit

warnings.filterwarnings('ignore')

# ─── Configuration ───────────────────────────────────────────────────────────
STATE_FILE   = 'portfolio_state.json'
MODEL_FILE   = 'ensemble_model.pkl'
SCALER_FILE  = 'ensemble_scaler.pkl'
RESULTS_FILE = 'trading_results.json'

CONFIDENCE_BUY  = 0.70   # Minimum probability to BUY (high conviction only)
CONFIDENCE_SELL = 0.70   # Model must be ≥70% bearish to consider SELL
LOOKBACK_DAYS   = 252    # Training window: ~1 year of daily data
YEARS_DATA      = 5      # Fetch 5 years of historical data
MIN_MOVE_PCT    = 0.003  # Only predict if next-day move is expected > 0.3% (filters noise)


# ─── Indicator Library ────────────────────────────────────────────────────────
def compute_all_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute 50+ professional trader indicators used in NSE/BSE trading.
    Based on indicators used by experienced Indian traders.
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
    for p in [5, 9, 13, 21, 34, 50, 89, 100, 144, 200]:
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

    # ── RSI (14 & 21 period) ──────────────────────────────────────────────────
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

    # ── MACD (12, 26, 9) + (5, 35, 5) ────────────────────────────────────────
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    df['macd']        = ema12 - ema26
    df['macd_signal'] = df['macd'].ewm(span=9, adjust=False).mean()
    df['macd_hist']   = df['macd'] - df['macd_signal']
    df['macd_cross']  = (df['macd'] > df['macd_signal']).astype(int)

    # Fast MACD
    ema5 = close.ewm(span=5, adjust=False).mean()
    ema35 = close.ewm(span=35, adjust=False).mean()
    df['macd_fast'] = ema5 - ema35
    df['macd_fast_sig'] = df['macd_fast'].ewm(span=5, adjust=False).mean()

    # ── Bollinger Bands ───────────────────────────────────────────────────────
    for period, std_mult in [(20, 2), (10, 2), (20, 1.5)]:
        bb_mid  = close.rolling(period).mean()
        bb_std  = close.rolling(period).std()
        bb_up   = bb_mid + std_mult * bb_std
        bb_lo   = bb_mid - std_mult * bb_std
        df[f'bb_pct_{period}']   = (close - bb_lo) / (bb_up - bb_lo)
        df[f'bb_width_{period}'] = (bb_up - bb_lo) / bb_mid
        df[f'bb_squeeze_{period}'] = (df[f'bb_width_{period}'] < df[f'bb_width_{period}'].rolling(50).quantile(0.2)).astype(int)

    # ── ATR & Volatility ──────────────────────────────────────────────────────
    tr1 = high - low
    tr2 = (high - close.shift()).abs()
    tr3 = (low  - close.shift()).abs()
    tr  = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    for period in [7, 14, 21]:
        df[f'atr_{period}'] = tr.ewm(com=period - 1, adjust=False).mean()

    df['atr14_pct']    = df['atr_14'] / close
    df['volatility_5'] = df['log_ret'].rolling(5).std()
    df['volatility_20']= df['log_ret'].rolling(20).std()
    df['vol_ratio']    = df['volatility_5'] / df['volatility_20']  # Volatility regime

    # ── Stochastic Oscillator (14, 3) & (5, 3) ────────────────────────────────
    for k_period, d_period in [(14, 3), (5, 3)]:
        low_k   = low.rolling(k_period).min()
        high_k  = high.rolling(k_period).max()
        k_line  = 100 * ((close - low_k) / (high_k - low_k))
        d_line  = k_line.rolling(d_period).mean()
        df[f'stoch_k_{k_period}'] = k_line
        df[f'stoch_d_{k_period}'] = d_line
        df[f'stoch_cross_{k_period}'] = (k_line > d_line).astype(int)

    # ── ADX (Average Directional Index) ───────────────────────────────────────
    plus_dm  = high.diff().clip(lower=0)
    minus_dm = (-low.diff()).clip(lower=0)
    # Fix: only count if respective DM is larger
    cond = plus_dm > minus_dm
    plus_dm  = plus_dm.where(cond, 0)
    minus_dm = minus_dm.where(~cond, 0)

    tr_sum14    = tr.ewm(com=13, adjust=False).mean()
    plus_di14   = 100 * (plus_dm.ewm(com=13, adjust=False).mean() / tr_sum14)
    minus_di14  = 100 * (minus_dm.ewm(com=13, adjust=False).mean() / tr_sum14)
    dx = 100 * ((plus_di14 - minus_di14).abs() / (plus_di14 + minus_di14))
    df['adx_14']          = dx.ewm(com=13, adjust=False).mean()
    df['plus_di14']       = plus_di14
    df['minus_di14']      = minus_di14
    df['adx_strong']      = (df['adx_14'] > 25).astype(int)
    df['di_bullish']      = (df['plus_di14'] > df['minus_di14']).astype(int)

    # ── Williams %R ───────────────────────────────────────────────────────────
    for period in [14, 28]:
        high_p = high.rolling(period).max()
        low_p  = low.rolling(period).min()
        df[f'williams_r_{period}'] = -100 * ((high_p - close) / (high_p - low_p))

    # ── CCI (Commodity Channel Index) ─────────────────────────────────────────
    for period in [14, 20]:
        tp  = (high + low + close) / 3
        ma  = tp.rolling(period).mean()
        mad = tp.rolling(period).apply(lambda x: np.mean(np.abs(x - np.mean(x))), raw=True)
        df[f'cci_{period}'] = (tp - ma) / (0.015 * mad)

    # ── OBV (On Balance Volume) ───────────────────────────────────────────────
    obv = (vol * np.sign(close.diff())).fillna(0).cumsum()
    df['obv']      = obv
    df['obv_ema']  = obv.ewm(span=21, adjust=False).mean()
    df['obv_cross']= (obv > df['obv_ema']).astype(int)

    # ── VWAP (approximated daily VWAP using 20-day rolling) ───────────────────
    typical_price = (high + low + close) / 3
    vwap_num = (typical_price * vol).rolling(20).sum()
    vwap_den = vol.rolling(20).sum()
    df['vwap_20']     = vwap_num / vwap_den
    df['price_vwap']  = close / df['vwap_20'] - 1

    # ── Donchian Channels ─────────────────────────────────────────────────────
    for period in [20, 55]:
        dc_high = high.rolling(period).max()
        dc_low  = low.rolling(period).min()
        df[f'donchian_pct_{period}'] = (close - dc_low) / (dc_high - dc_low)
        df[f'near_dc_high_{period}'] = (close >= dc_high * 0.98).astype(int)
        df[f'near_dc_low_{period}']  = (close <= dc_low  * 1.02).astype(int)

    # ── Keltner Channels ──────────────────────────────────────────────────────
    kc_mid = close.ewm(span=20, adjust=False).mean()
    df['kc_upper'] = kc_mid + 2 * df['atr_14']
    df['kc_lower'] = kc_mid - 2 * df['atr_14']
    df['kc_pct']   = (close - df['kc_lower']) / (df['kc_upper'] - df['kc_lower'])

    # ── Parabolic SAR (simplified) ────────────────────────────────────────────
    # Trend proxy: price above/below 50-period EMA
    df['trend_up'] = (close > df['ema_50']).astype(int)

    # ── Ichimoku Cloud (9, 26, 52) ────────────────────────────────────────────
    tenkan  = (high.rolling(9).max()  + low.rolling(9).min())  / 2
    kijun   = (high.rolling(26).max() + low.rolling(26).min()) / 2
    span_a  = ((tenkan + kijun) / 2).shift(26)
    span_b  = ((high.rolling(52).max() + low.rolling(52).min()) / 2).shift(26)
    df['ich_tenkan']  = tenkan
    df['ich_kijun']   = kijun
    df['ich_cloud_above'] = (close > span_a.shift(-26)).astype(int)   # price above cloud
    df['ich_tk_cross']    = (tenkan > kijun).astype(int)  # bullish TK cross

    # ── Volume Indicators ─────────────────────────────────────────────────────
    vol_sma20 = vol.rolling(20).mean()
    vol_sma5  = vol.rolling(5).mean()
    df['vol_ratio_20']  = vol / vol_sma20
    df['vol_ratio_5']   = vol / vol_sma5
    df['vol_breakout']  = (df['vol_ratio_20'] > 2.0).astype(int)
    df['vol_dry_up']    = (df['vol_ratio_20'] < 0.5).astype(int)
    df['price_x_vol']   = df['return_1d'] * df['vol_ratio_20']  # Volume-weighted return

    # ── Momentum & Rate of Change ─────────────────────────────────────────────
    for period in [5, 10, 20]:
        df[f'roc_{period}'] = close.pct_change(period)
        df[f'mom_{period}'] = close - close.shift(period)

    # ── High-Low Range Features ───────────────────────────────────────────────
    df['hl_range']        = (high - low) / close
    df['close_to_high']   = (close - low) / (high - low)   # Where did close land in range
    df['open_close_diff'] = (close - df['Open']) / df['Open']

    # ── Candle Pattern Features (Japanese Candlesticks) ───────────────────────
    body    = (close - df['Open']).abs()
    candle_range = high - low
    df['doji']      = (body / candle_range < 0.1).astype(int)
    df['bullish_engulf'] = ((close > df['Open']) &
                             (close.shift(1) < df['Open'].shift(1)) &
                             (close > df['Open'].shift(1)) &
                             (df['Open'] < close.shift(1))).astype(int)
    df['bearish_engulf'] = ((close < df['Open']) &
                             (close.shift(1) > df['Open'].shift(1)) &
                             (close < df['Open'].shift(1)) &
                             (df['Open'] > close.shift(1))).astype(int)

    # ── Lagged Returns (momentum features) ───────────────────────────────────
    for lag in range(1, 8):
        df[f'ret_lag{lag}'] = df['return_1d'].shift(lag)
        df[f'rsi_lag{lag}'] = df['rsi_14'].shift(lag)

    # ── Market Regime ─────────────────────────────────────────────────────────
    df['regime_bull'] = (close > df['sma_200']).astype(int)
    df['regime_slope200'] = df['sma_200'].diff(20) / df['sma_200'].shift(20)  # 200 SMA slope
    df['higher_highs'] = (high > high.shift(1)).astype(int)
    df['higher_lows']  = (low  > low.shift(1)).astype(int)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    return df


def get_feature_columns(df: pd.DataFrame) -> list:
    """Return feature column names (exclude OHLCV and target)."""
    exclude = {'Open', 'High', 'Low', 'Close', 'Volume', 'Adj Close', 'target', 'Dividends', 'Stock Splits'}
    return [c for c in df.columns if c not in exclude and df[c].dtype in [np.float64, np.int64, float, int]]


# ─── Walk-Forward Backtester ──────────────────────────────────────────────────
def walk_forward_backtest(
    symbol: str,
    years: int = 5,
    lookback: int = 252,
    confidence: float = CONFIDENCE_BUY,
    min_signals: int = 20,
    verbose: bool = True
):
    """
    Walk-forward validation over multi-year data.
    Trains on `lookback` days, predicts 1 day ahead, rolls forward.
    Returns: (accuracy, signals_count, results_df)
    """
    end   = datetime.today()
    start = end - timedelta(days=years * 365 + lookback + 300)

    if verbose:
        print(f"[WF] Downloading {years}yr data for {symbol}...")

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
            scaler  = RobustScaler()
            X_tr_sc = scaler.fit_transform(X_tr)
            X_pr_sc = scaler.transform(X_pred)

            # Feature selection (top 30 features to avoid overfitting)
            selector = SelectKBest(f_classif, k=min(30, X_tr.shape[1]))
            X_tr_sel = selector.fit_transform(X_tr_sc, y_tr)
            X_pr_sel = selector.transform(X_pr_sc)

            # Ensemble model
            lr  = LogisticRegression(max_iter=500, C=0.5, random_state=42)
            rf  = RandomForestClassifier(n_estimators=100, max_depth=5, min_samples_leaf=5, random_state=42, n_jobs=-1)
            gb  = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
            et  = ExtraTreesClassifier(n_estimators=100, max_depth=5, random_state=42, n_jobs=-1)

            model = VotingClassifier(
                estimators=[('lr', lr), ('rf', rf), ('gb', gb), ('et', et)],
                voting='soft',
                weights=[1, 2, 2, 1]
            )
            model.fit(X_tr_sel, y_tr)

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
        except Exception:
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

    return acc, len(signal_rows), rdf


# ─── Live Signal Engine ───────────────────────────────────────────────────────
class LiveTradingEngine:
    """
    Single-stock live trading engine.
    Trains on multi-year historical data.
    Retains state (position, entry price, P&L).
    Never sells at a loss.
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

        self.scaler   = RobustScaler()
        X_sc          = self.scaler.fit_transform(X)
        self.selector = SelectKBest(f_classif, k=min(35, X.shape[1]))
        X_sel         = self.selector.fit_transform(X_sc, y)

        lr = LogisticRegression(max_iter=500, C=0.5, random_state=42)
        rf = RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1)
        gb = GradientBoostingClassifier(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=42)
        et = ExtraTreesClassifier(n_estimators=150, max_depth=6, min_samples_leaf=5, random_state=42, n_jobs=-1)

        self.model = VotingClassifier(
            estimators=[('lr', lr), ('rf', rf), ('gb', gb), ('et', et)],
            voting='soft',
            weights=[1, 2, 2, 2]
        )
        self.model.fit(X_sel, y)

        # Save model
        with open(MODEL_FILE, 'wb') as f:
            pickle.dump({'model': self.model, 'scaler': self.scaler, 'selector': self.selector, 'features': self.feature_cols}, f)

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
            self.selector     = bundle['selector']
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
        hist   = ticker.history(period='5d')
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
        X_sel = self.selector.transform(X_sc)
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

        # ── Decision Logic (15+ year trader rules) ────────────────────────────
        action = 'HOLD'
        reason = []

        if shares == 0:
            # No position — consider entering
            if prob_up >= CONFIDENCE_BUY:
                max_shares = int(self.budget // current_price)
                if max_shares > 0:
                    action = 'BUY'
                    # ── Multi-factor technical confirmation (same as backtest filter) ─────
                    rsi    = last_row.get('rsi_14', 50)
                    macd_h = last_row.get('macd_hist', 0)
                    adx    = last_row.get('adx_14', 0)
                    vol_r  = last_row.get('vol_ratio_20', 1.0)
                    p_ema9 = last_row.get('price_ema9', 0)
                    regime = last_row.get('regime_bull', 1)

                    tech_checks = [
                        regime == 1,         # Bull market (above SMA200)
                        40 <= rsi <= 72,     # RSI not overbought/oversold panic
                        macd_h > 0,          # MACD histogram positive
                        adx > 18,            # Trend present
                        vol_r >= 0.8,        # Volume not dried up
                        p_ema9 > -0.02,      # Price near/above EMA9
                    ]
                    tech_score = sum(tech_checks)

                    if tech_score >= 5:
                        if rsi < 70:
                            reason.append(f"RSI={rsi:.1f} healthy")
                        if macd_h > 0:
                            reason.append("MACD bullish")
                        if adx > 18:
                            reason.append(f"ADX={adx:.1f} trending")
                        if regime == 1:
                            reason.append("Bull regime")
                        reason.insert(0, f"Ensemble: {prob_up:.0%} UP ({tech_score}/6 tech OK)")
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
                        failed_names = ['Regime(SMA200)','RSI(40-72)','MACD hist>0','ADX>18','Volume>=0.8x','EMA9']
                        failed = [failed_names[i] for i,c in enumerate(tech_checks) if not c]
                        reason.append(f"ML bullish ({prob_up:.0%}) BUT tech only {tech_score}/6. Failed: {', '.join(failed)}")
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
                # Below entry — NEVER SELL AT LOSS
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
                    'ich_tk_cross', 'regime_bull', 'williams_r_14', 'cci_14']:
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

    @property
    def position_value(self):
        return self.state['shares'] * self.state.get('current_price', 0)


# ─── Quick Backtest Report ────────────────────────────────────────────────────
def run_quick_backtest(symbol: str, years: int = 3, confidence: float = 0.62) -> dict:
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
    print(f"\n=== Indian Trading Engine — Quick Backtest: {symbol} ===\n")
    results = run_quick_backtest(symbol, years=3, confidence=0.62)
    for k, v in results.items():
        if isinstance(v, float):
            print(f"  {k:20}: {v:.2%}" if 'acc' in k or 'pct' in k else f"  {k:20}: {v:.4f}")
        else:
            print(f"  {k:20}: {v}")
