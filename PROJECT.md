# Project: Indian Stock Market search, optimization, and live alerting framework

## Architecture
The framework will be modular and clean, containing:
1. **Data Downloader (`downloader.py`)**: Fetches multi-year historical daily stock data for liquid Indian stocks (e.g., Nifty 50 constituents) via `yfinance`.
2. **Feature Generator (`features.py`)**: Generates standard and advanced technical indicators (EMA/SMA crossovers, RSI, MACD, Bollinger Bands, ATR, Stochastics, ADX, VWAP, Volume breakouts) in parameterized configurations.
3. **Optimizer (`optimizer.py`)**: Executes walk-forward optimization, grid searching combinations of models (Logistic Regression, Random Forest, Gradient Boosting/XGBoost), indicators, lookback periods, and confidence thresholds. Prevents overfitting by requiring at least 3 years validation and >= 30 signals.
4. **Live Alerting Dashboard (`dashboard.py`)**: Implements an interactive console/text-based dashboard fetching real-time intraday price updates, running the optimized signal model, playing sound beeps using `winsound.Beep`, and enforcing a strict profit-only selling rule.

```
c:/Users/flame/Desktop/TradingAI/projects/indian_trading_opt/
├── __init__.py
├── downloader.py
├── features.py
├── optimizer.py
├── dashboard.py
└── tests/
    ├── __init__.py
    ├── test_downloader.py
    ├── test_features.py
    ├── test_optimizer.py
    └── test_dashboard.py
```

## Milestones
| # | Name | Scope | Dependencies | Status | Conversation ID |
|---|------|-------|-------------|--------|-----------------|
| 1 | E2E Test Suite | Create test infrastructure & test cases (Tiers 1-4) | None | DONE | c531c2cf-2061-4d07-b269-c424626a6b69 |
| 2 | Stock Data Downloader | Implement daily data fetching & cleaning | None | IN_PROGRESS | ebe87a7b-2fcc-46cf-a14c-bd0011bce905 |
| 3 | Feature Generator | Implement parameterizable technical indicators | M2 | IN_PROGRESS | ebe87a7b-2fcc-46cf-a14c-bd0011bce905 |
| 4 | Walk-Forward Optimizer | Implement ML models grid-search & walk-forward | M2, M3 | IN_PROGRESS | ebe87a7b-2fcc-46cf-a14c-bd0011bce905 |
| 5 | Live Alerting Dashboard | Real-time monitoring loop, Winsound beep alerts | M4 | IN_PROGRESS | ebe87a7b-2fcc-46cf-a14c-bd0011bce905 |
| 6 | Integration & Verification | Pass 100% E2E tests, Adversarial Hardening (Tier 5), Audit | M1, M5 | IN_PROGRESS | ebe87a7b-2fcc-46cf-a14c-bd0011bce905 |

## Interface Contracts

### Downloader Interface
- `download_stock_data(tickers: list, start_date: str, end_date: str) -> pd.DataFrame`
  - Input: List of ticker symbols, date strings (`YYYY-MM-DD`).
  - Output: DataFrame with columns `Date`, `Ticker`, `Open`, `High`, `Low`, `Close`, `Volume`.
  - Error: Raise `ValueError` if download fails or tickers are invalid.

### Feature Generator Interface
- `generate_features(data: pd.DataFrame, config: dict) -> pd.DataFrame`
  - Input: DataFrame of stock prices, configurations dict (indicator types, periods).
  - Output: DataFrame containing calculated indicators.

### Optimizer Interface
- `optimize_model(data: pd.DataFrame, models: list, config: dict) -> dict`
  - Input: Data with indicators, list of scikit-learn/xgboost models, parameter grids.
  - Output: Dictionary containing best model, indicators subset, parameters, validation metrics (accuracy, precision, recall, signal counts).

### Dashboard / Alerting Interface
- `run_dashboard(ticker: str, model_path: str, portfolio_path: str) -> None`
  - Input: Stock ticker, path to saved best model, path to portfolio JSON.
  - Action: Runs monitoring loop, computes real-time predictions, sounds `winsound.Beep` for BUY/SELL, handles positions.
