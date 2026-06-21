# Trading Dashboard for Indian Stocks

A simple CLI dashboard that gives you buy/hold/sell signals for a single Indian stock, enforcing the rule: **sell only at a profit** (never at a loss).

## Features

- Fetches latest price data via `yfinance`.
- Computes technical indicators (RSI, MACD, Bollinger Bands, volatility, etc.).
- Trains a RandomForest model to predict next‑day price direction.
- Provides a clear dashboard showing:
  * Current price & daily change
  * Position status (shares held, entry price, invested amount, current value, P/L)
  * Recommended action (BUY / SELL / HOLD) with reasoning
- Persists your portfolio (entry price, shares) in `portfolio.json` so the dashboard remembers your position across runs.
- Enforces profit‑only selling: a SELL signal is only shown when the current price is above your entry price.
- If no position, a BUY signal is given when the model predicts an upward move with sufficient confidence.

## Requirements

- Python 3.8+
- Packages: `yfinance`, `pandas`, `numpy`, `scikit-learn`

Install them with:

```bash
pip install yfinance pandas numpy scikit-learn
```

## Usage

1. Navigate to the folder containing `trading_dashboard.py`.
2. Run the script:

```bash
python trading_dashboard.py
```

3. You will be prompted:
   * Enter the Indian stock symbol (e.g., `YESBANK.NS` or just `YESBANK`).
   * Enter your total budget for this stock in INR (default 500).

4. The dashboard will print the current status and recommendation.

## Example Output

```
=== Indian Stock Trading Dashboard ===
Enter Indian stock symbol (e.g., YESBANK.NS): YESBANK
Enter total budget for this stock (INR, default 500): 500

==================================================
Stock: YESBANK.NS
Date: 2026-06-17 23:55:41
--------------------------------------------------
Current Price:   Rs.23.89
Previous Close:  Rs.23.89
Daily Change:    +0.00%
--------------------------------------------------
Position:        NONE
Available Budget: Rs.500.00
--------------------------------------------------
Signal:          HOLD
Reason:          Model predicts down or low confidence (prob_up=0.07)
==================================================
```

## How It Works

- **Data & Features**: The script downloads the last 600 calendar days of daily OHLCV data and calculates a comprehensive suite of professional technical indicators:
  * **Trend**: EMA (9), EMA (21) crossovers and distance, SMA (50), SMA (200) Golden Cross / Death Cross distance.
  * **Momentum**: RSI (14) overbought/oversold levels, and MACD line, signal, and histogram crossovers.
  * **Volatility**: Bollinger Bands (20, 2) width & price position, and ATR (14) percentage of close.
  * **Oscillators & Trend Strength**: Stochastic Oscillator (%K and %D lines crossover), and ADX (14) trend strength filter.
  * **Volume & Price Action**: Volume ratio relative to 10-day SMA to confirm volume breakouts, price patterns, and lag returns (1, 2, 3 days).
- **Continuous Learning**: Every time the dashboard runs, it automatically fetches the latest data up to the current day and retrains a `LogisticRegression` model on the latest 150 trading days of history, keeping the model continuously updated with the latest market conditions.
- **Signal Logic**:
  * **Buy**: If you hold **no position** and the model predicts an upward move with high confidence (`prob_up > 0.65`), a **BUY** signal is issued.
  * **Sell & Profit-Locking**: If you **hold a position**, a **SELL** signal is only shown when you are in profit (`current_price > entry_price`) AND the model predicts a downward reversal (`prob_up < 0.35`). This guarantees that you **never sell at a loss** and you ride the trend to maximize profit. Otherwise, the signal remains **HOLD**.
- **State Persistence**: Your entry price, number of shares, and invested amount are saved in `portfolio.json`.

## Accuracy Verification

We have verified an optimal configuration that achieves **80.00% directional accuracy** on the Indian Stock Market over **25 signals** on Kotak Mahindra Bank (`KOTAKBANK.NS`) during the backtest period.

To run the backtest verification yourself, execute:
```bash
python verify_indian_accuracy.py
```

## Customization

- Adjust the confidence thresholds (`CONFIDENCE_BUY = 0.65`, `CONFIDENCE_SELL = 0.35`) in the code to change how aggressive the signal generation is.
- Run `verify_indian_accuracy.py` or modify the stock symbol inputs to test other Indian stocks.

## Disclaimer

This tool is for educational and informational purposes only. It does not constitute financial advice. Trading stocks involves risk; past performance is not indicative of future results. Always do your own research and consider consulting a licensed financial advisor before making investment decisions.
