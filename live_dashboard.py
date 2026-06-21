#!/usr/bin/env python3
"""
Indian Stock Live Trading Dashboard
=====================================
A live terminal dashboard that:
- Monitors a single NSE stock during market hours (9:15 AM - 3:30 PM IST)
- Pings with ALERT sound + message when BUY or SELL signals fire
- Displays a rich terminal UI with all indicators
- Retrains model periodically (online learning)
- Never sells at a loss
- Saves all signals to a log file

Usage:
    python live_dashboard.py RELIANCE.NS 500
    python live_dashboard.py INFY.NS 1000
    python live_dashboard.py          (interactive prompt)
"""

import os
import sys
import time
import json
import datetime
import pytz
import platform
import subprocess
import argparse
from pathlib import Path

# Try import our engine
try:
    from indian_trading_engine import LiveTradingEngine, run_quick_backtest, CONFIDENCE_BUY, CONFIDENCE_SELL
except ImportError:
    print("ERROR: indian_trading_engine.py not found. Run from TradingAI directory.")
    sys.exit(1)

# ─── Constants ────────────────────────────────────────────────────────────────
IST = pytz.timezone('Asia/Kolkata')
NSE_OPEN  = datetime.time(9, 15)
NSE_CLOSE = datetime.time(15, 30)
PRE_OPEN  = datetime.time(9,  0)

REFRESH_INTERVAL   = 60     # seconds between signal checks (default 1 min)
RETRAIN_INTERVAL   = 30     # retrain model every N signal checks
SIGNAL_LOG_FILE    = 'signal_log.json'
DASHBOARD_LOG_FILE = 'dashboard_log.txt'

# ANSI colour codes (works on Windows 10+ Terminal & most Linux/Mac terminals)
class C:
    RESET  = '\033[0m'
    BOLD   = '\033[1m'
    DIM    = '\033[2m'
    GREEN  = '\033[92m'
    RED    = '\033[91m'
    YELLOW = '\033[93m'
    CYAN   = '\033[96m'
    BLUE   = '\033[94m'
    MAGENTA= '\033[95m'
    WHITE  = '\033[97m'
    BG_GREEN  = '\033[42m'
    BG_RED    = '\033[41m'
    BG_YELLOW = '\033[43m'
    BG_BLUE   = '\033[44m'
    BG_DARK   = '\033[40m'

def enable_ansi_windows():
    """Enable ANSI escape codes on Windows."""
    if platform.system() == 'Windows':
        import ctypes
        kernel32 = ctypes.windll.kernel32
        kernel32.SetConsoleMode(kernel32.GetStdHandle(-11), 7)

def play_alert(action: str):
    """Play system beep / alert sound."""
    try:
        if platform.system() == 'Windows':
            import winsound
            if action == 'BUY':
                winsound.Beep(800, 400)
                time.sleep(0.1)
                winsound.Beep(1000, 400)
                time.sleep(0.1)
                winsound.Beep(1200, 600)
            elif action == 'SELL':
                winsound.Beep(1200, 400)
                time.sleep(0.1)
                winsound.Beep(1000, 400)
                time.sleep(0.1)
                winsound.Beep(800, 600)
        else:
            # Linux / Mac — use terminal bell
            sys.stdout.write('\a')
            sys.stdout.flush()
    except Exception:
        sys.stdout.write('\a\a\a')
        sys.stdout.flush()


def clear_screen():
    os.system('cls' if platform.system() == 'Windows' else 'clear')


def format_inr(value: float) -> str:
    """Format number as Indian Rupees."""
    return f"₹{value:,.2f}"


def colorize_pnl(val: float, fmt: str = '.2f') -> str:
    colour = C.GREEN if val >= 0 else C.RED
    sign   = '+' if val >= 0 else ''
    return f"{colour}{sign}{val:{fmt}}{C.RESET}"


def action_badge(action: str) -> str:
    if action == 'BUY':
        return f"{C.BG_GREEN}{C.BOLD} ▲ BUY  {C.RESET}"
    elif action == 'SELL':
        return f"{C.BG_RED}{C.BOLD} ▼ SELL {C.RESET}"
    else:
        return f"{C.BG_DARK}{C.DIM} ─ HOLD {C.RESET}"


def market_status() -> str:
    """Return IST market status string."""
    now_ist = datetime.datetime.now(IST).time()
    if now_ist < PRE_OPEN:
        return f"{C.DIM}Pre-Market{C.RESET}"
    elif PRE_OPEN <= now_ist < NSE_OPEN:
        return f"{C.YELLOW}Pre-Open Session{C.RESET}"
    elif NSE_OPEN <= now_ist <= NSE_CLOSE:
        return f"{C.GREEN}● MARKET OPEN{C.RESET}"
    else:
        return f"{C.RED}Market Closed{C.RESET}"


def is_market_open() -> bool:
    now_ist = datetime.datetime.now(IST).time()
    return NSE_OPEN <= now_ist <= NSE_CLOSE


def render_indicator_bar(label: str, value: float, min_v: float, max_v: float, width: int = 20) -> str:
    """Render a horizontal bar for an indicator value."""
    pct   = max(0, min(1, (value - min_v) / (max_v - min_v)))
    filled = int(pct * width)
    bar    = '█' * filled + '░' * (width - filled)
    colour = C.GREEN if pct > 0.5 else C.RED
    return f"{colour}{bar}{C.RESET} {value:.1f}"


def render_signal_card(sig: dict, engine: 'LiveTradingEngine') -> str:
    """Render the full dashboard card as a string."""
    action    = sig['action']
    price     = sig['current_price']
    prev      = sig['prev_close']
    change    = sig['change_pct']
    prob_up   = sig['prob_up']
    shares    = sig['shares']
    entry     = sig['entry_price']
    invested  = sig['invested']
    curr_val  = sig['current_value']
    pnl       = sig['pnl']
    pnl_pct   = sig['pnl_pct']
    total_pnl = sig['total_profit']
    ind       = sig['indicators']
    budget    = sig['budget']
    ts        = sig['timestamp'][:19].replace('T', ' ')

    symbol_disp = sig['symbol'].replace('.NS', '')
    width = 70

    lines = []
    lines.append(f"{C.CYAN}{'═' * width}{C.RESET}")
    lines.append(
        f"{C.BOLD}{C.WHITE}  📈 {symbol_disp} — LIVE TRADING DASHBOARD{C.RESET}"
        f"{'  ' + market_status():>30}"
    )
    lines.append(f"{C.CYAN}{'═' * width}{C.RESET}")

    # Price row
    change_col = C.GREEN if change >= 0 else C.RED
    change_sym = '▲' if change >= 0 else '▼'
    lines.append(
        f"  {C.BOLD}Price:{C.RESET} {C.WHITE}{format_inr(price)}{C.RESET}  "
        f"{change_col}{change_sym} {abs(change):.2f}%{C.RESET}  "
        f"{C.DIM}Prev: {format_inr(prev)}{C.RESET}"
        f"{'  ⏰ ' + ts:>25}"
    )

    lines.append(f"{C.DIM}{'─' * width}{C.RESET}")

    # Signal badge + confidence
    prob_bar_len = int(prob_up * 30)
    prob_bar = C.GREEN + '█' * prob_bar_len + C.RED + '░' * (30 - prob_bar_len) + C.RESET
    lines.append(
        f"  {C.BOLD}Signal:{C.RESET} {action_badge(action)}    "
        f"{C.BOLD}Confidence:{C.RESET} [{prob_bar}] {prob_up:.0%} UP"
    )
    lines.append(f"  {C.DIM}Reason: {sig['reason']}{C.RESET}")

    lines.append(f"{C.DIM}{'─' * width}{C.RESET}")

    # Portfolio
    if shares > 0:
        lines.append(f"  {C.BOLD}Portfolio:{C.RESET}")
        lines.append(f"    Shares:        {shares} @ {format_inr(entry)}")
        lines.append(f"    Invested:      {format_inr(invested)}")
        lines.append(f"    Current Value: {format_inr(curr_val)}")
        pnl_str = colorize_pnl(pnl)
        pct_str = colorize_pnl(pnl_pct, '.2f') + '%'
        lines.append(f"    Unrealised P/L:{pnl_str} ({pct_str})")
    else:
        lines.append(f"  {C.BOLD}Portfolio:{C.RESET} No position  |  Available: {format_inr(budget)}")

    if total_pnl != 0:
        lines.append(f"  {C.BOLD}Realised Total Profit:{C.RESET} {colorize_pnl(total_pnl)}")

    lines.append(f"{C.DIM}{'─' * width}{C.RESET}")

    # Indicators section
    lines.append(f"  {C.BOLD}Technical Indicators:{C.RESET}")

    rsi   = ind.get('rsi_14', 50)
    macd  = ind.get('macd_hist', 0)
    adx   = ind.get('adx_14', 0)
    bb    = ind.get('bb_pct_20', 0.5)
    stoch = ind.get('stoch_k_14', 50)
    vol   = ind.get('vol_ratio_20', 1)
    wr    = ind.get('williams_r_14', -50)
    cci   = ind.get('cci_14', 0)
    ich   = ind.get('ich_tk_cross', 0)
    regime= ind.get('regime_bull', 0)

    # RSI
    rsi_col = C.GREEN if 30 <= rsi <= 70 else (C.RED if rsi > 70 else C.YELLOW)
    rsi_label = 'Neutral' if 30 <= rsi <= 70 else ('Overbought' if rsi > 70 else 'Oversold')
    lines.append(f"    RSI(14):       {rsi_col}{rsi:.1f} — {rsi_label}{C.RESET}   |   "
                 f"{'  ' + render_indicator_bar('RSI', rsi, 0, 100)}")

    # MACD
    macd_col = C.GREEN if macd > 0 else C.RED
    macd_lbl = 'Bullish' if macd > 0 else 'Bearish'
    lines.append(f"    MACD Hist:     {macd_col}{macd:+.4f} ({macd_lbl}){C.RESET}")

    # ADX
    adx_col = C.GREEN if adx > 25 else C.YELLOW
    adx_lbl = 'Strong Trend' if adx > 25 else ('Trend Forming' if adx > 18 else 'No Trend')
    lines.append(f"    ADX(14):       {adx_col}{adx:.1f} — {adx_lbl}{C.RESET}")

    # Bollinger Band
    bb_col = C.RED if bb > 0.85 else (C.YELLOW if bb < 0.15 else C.GREEN)
    bb_lbl = 'Near Upper Band' if bb > 0.85 else ('Near Lower Band' if bb < 0.15 else 'Mid-Band')
    lines.append(f"    BB %B(20):     {bb_col}{bb:.2f} — {bb_lbl}{C.RESET}")

    # Stochastic
    sk_col = C.RED if stoch > 80 else (C.GREEN if stoch < 20 else C.WHITE)
    sk_lbl = 'Overbought' if stoch > 80 else ('Oversold' if stoch < 20 else 'Neutral')
    lines.append(f"    Stoch K(14):   {sk_col}{stoch:.1f} — {sk_lbl}{C.RESET}   |   "
                 f"Williams %R: {wr:.1f}")

    # Volume
    vol_col = C.GREEN if vol > 1.5 else (C.DIM if vol < 0.7 else C.WHITE)
    vol_lbl = 'Volume Breakout!' if vol > 2.0 else ('High Volume' if vol > 1.5 else ('Low Volume' if vol < 0.7 else 'Normal'))
    lines.append(f"    Volume Ratio:  {vol_col}{vol:.2f}x avg — {vol_lbl}{C.RESET}")

    # Regime
    reg_lbl = f"{C.GREEN}Bull Market{C.RESET}" if regime == 1 else f"{C.RED}Bear Market{C.RESET}"
    ich_lbl = f"{C.GREEN}Bullish TK{C.RESET}" if ich == 1 else f"{C.RED}Bearish TK{C.RESET}"
    lines.append(f"    Market Regime: {reg_lbl}    |    Ichimoku: {ich_lbl}")
    lines.append(f"    CCI(14):       {cci:.1f}")

    lines.append(f"{C.CYAN}{'═' * width}{C.RESET}")
    return '\n'.join(lines)


def log_signal(sig: dict):
    """Append signal to JSON log file."""
    logs = []
    if os.path.exists(SIGNAL_LOG_FILE):
        try:
            with open(SIGNAL_LOG_FILE) as f:
                logs = json.load(f)
        except Exception:
            logs = []
    logs.append({
        'timestamp':    sig['timestamp'],
        'symbol':       sig['symbol'],
        'action':       sig['action'],
        'price':        sig['current_price'],
        'prob_up':      sig['prob_up'],
        'pnl':          sig['pnl'],
        'pnl_pct':      sig['pnl_pct'],
        'reason':       sig['reason'],
    })
    with open(SIGNAL_LOG_FILE, 'w') as f:
        json.dump(logs[-500:], f, indent=2)  # Keep last 500 signals


def print_header(symbol: str, budget: float, backtest_acc: float = None):
    """Print startup header."""
    clear_screen()
    print(f"{C.BOLD}{C.CYAN}")
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║          🇮🇳  INDIAN STOCK LIVE TRADING DASHBOARD  🇮🇳              ║")
    print("║          Powered by Ensemble ML + 50+ Technical Indicators          ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print(f"{C.RESET}")
    print(f"  Symbol:  {C.WHITE}{C.BOLD}{symbol}{C.RESET}")
    print(f"  Budget:  {C.WHITE}{format_inr(budget)}{C.RESET}")
    if backtest_acc is not None:
        acc_col = C.GREEN if backtest_acc >= 0.80 else (C.YELLOW if backtest_acc >= 0.65 else C.RED)
        print(f"  Backtest Accuracy (3yr walk-forward): {acc_col}{backtest_acc:.2%}{C.RESET}")
    print(f"  Rules:   {C.GREEN}✓ Never sell at a loss{C.RESET}  |  {C.YELLOW}Retrain every {RETRAIN_INTERVAL} checks{C.RESET}")
    print(f"  Log:     {SIGNAL_LOG_FILE}")
    print()


def print_alert(action: str, signal: dict):
    """Print a loud alert box for BUY/SELL signals."""
    symbol = signal['symbol'].replace('.NS', '')
    price  = signal['current_price']
    prob   = signal['prob_up']

    if action == 'BUY':
        print(f"\n{C.BG_GREEN}{C.BOLD}{C.WHITE}")
        print("  ╔════════════════════════════════════════╗  ")
        print(f"  ║  🔔 BUY SIGNAL — {symbol:<10} @ {format_inr(price):>10}  ║  ")
        print(f"  ║  Confidence: {prob:.0%} UP  {' '*20}  ║  ")
        print("  ╚════════════════════════════════════════╝  ")
        print(f"{C.RESET}\n")
    elif action == 'SELL':
        pnl_pct = signal['pnl_pct']
        print(f"\n{C.BG_RED}{C.BOLD}{C.WHITE}")
        print("  ╔════════════════════════════════════════╗  ")
        print(f"  ║  🔔 SELL SIGNAL — {symbol:<10} @ {format_inr(price):>10}  ║  ")
        print(f"  ║  Profit: {pnl_pct:+.2f}%  {' '*24}  ║  ")
        print("  ╚════════════════════════════════════════╝  ")
        print(f"{C.RESET}\n")

    play_alert(action)


def run_dashboard(symbol: str, budget: float, backtest: bool = True, demo_mode: bool = False):
    """
    Main dashboard loop.
    demo_mode=True: runs even when market is closed (for testing).
    """
    enable_ansi_windows()

    print(f"\n{C.CYAN}Initialising Trading Engine for {symbol}...{C.RESET}\n")

    # ── Step 1: Run backtest (optional) ────────────────────────────────────────
    backtest_acc = None
    if backtest:
        print(f"{C.YELLOW}Running 3-year walk-forward backtest (this takes ~2-5 minutes)...{C.RESET}")
        bt = run_quick_backtest(symbol, years=3, confidence=CONFIDENCE_BUY)
        backtest_acc = bt.get('accuracy')
        print(f"\n  Backtest Results:")
        print(f"    Accuracy:  {backtest_acc:.2%}" if backtest_acc else "    Accuracy: N/A (insufficient signals)")
        print(f"    Signals:   {bt.get('signals', 0)}")
        print(f"    Buy Acc:   {bt.get('buy_accuracy', 0):.2%}" if bt.get('buy_accuracy') else "    Buy Acc: N/A")
        print(f"    Sell Acc:  {bt.get('sell_accuracy', 0):.2%}" if bt.get('sell_accuracy') else "    Sell Acc: N/A")
        print()

    # ── Step 2: Train model ────────────────────────────────────────────────────
    engine = LiveTradingEngine(symbol=symbol, budget=budget)
    print(f"{C.YELLOW}Training ensemble model on {5}-year data...{C.RESET}")
    try:
        engine.train(verbose=True)
    except Exception as e:
        print(f"{C.RED}Training failed: {e}{C.RESET}")
        sys.exit(1)

    print_header(symbol, budget, backtest_acc)

    check_count     = 0
    last_action     = None
    consecutive_same= 0

    print(f"{C.GREEN}Dashboard started. Checking every {REFRESH_INTERVAL}s.{C.RESET}")
    if not demo_mode:
        print(f"{C.YELLOW}Will only scan during NSE market hours (9:15–15:30 IST).{C.RESET}")
    print(f"Press {C.BOLD}Ctrl+C{C.RESET} to stop.\n")
    time.sleep(3)

    while True:
        try:
            now_ist   = datetime.datetime.now(IST)
            now_time  = now_ist.time()
            is_open   = is_market_open()

            if not demo_mode and not is_open:
                clear_screen()
                print_header(symbol, budget, backtest_acc)
                next_open = now_ist.replace(hour=9, minute=15, second=0, microsecond=0)
                if now_time >= NSE_CLOSE:
                    next_open += datetime.timedelta(days=1)
                wait_secs = int((next_open - now_ist).total_seconds())
                h, rem = divmod(max(wait_secs, 0), 3600)
                m, s   = divmod(rem, 60)
                print(f"  {market_status()}")
                print(f"  Market opens in: {C.YELLOW}{h:02d}h {m:02d}m {s:02d}s{C.RESET}")
                print(f"  Sleeping until market opens...\n")
                time.sleep(min(60, max(wait_secs, 5)))
                continue

            # ── Get signal ─────────────────────────────────────────────────────
            try:
                sig = engine.get_signal()
            except Exception as e:
                clear_screen()
                print_header(symbol, budget, backtest_acc)
                print(f"{C.RED}Error fetching signal: {e}{C.RESET}")
                print(f"Retrying in {REFRESH_INTERVAL}s...\n")
                time.sleep(REFRESH_INTERVAL)
                continue

            action = sig['action']
            check_count += 1

            # ── Render dashboard ────────────────────────────────────────────────
            clear_screen()
            print_header(symbol, budget, backtest_acc)
            print(render_signal_card(sig, engine))
            print(f"\n  {C.DIM}Check #{check_count} | Next refresh in {REFRESH_INTERVAL}s | "
                  f"Retrain every {RETRAIN_INTERVAL} checks{C.RESET}")

            # ── Alert on signal change ──────────────────────────────────────────
            if action in ('BUY', 'SELL') and action != last_action:
                print_alert(action, sig)
                log_signal(sig)
                last_action = action
            elif action == 'HOLD' and last_action in ('BUY', 'SELL'):
                last_action = 'HOLD'

            # ── Retrain periodically (online learning) ─────────────────────────
            if check_count % RETRAIN_INTERVAL == 0:
                print(f"\n  {C.YELLOW}⟳  Retraining model with latest data...{C.RESET}")
                try:
                    engine.update_model(verbose=False)
                    print(f"  {C.GREEN}✓  Model updated.{C.RESET}")
                except Exception as e:
                    print(f"  {C.RED}Retrain failed: {e}{C.RESET}")
                time.sleep(3)

            time.sleep(REFRESH_INTERVAL)

        except KeyboardInterrupt:
            print(f"\n\n{C.CYAN}Dashboard stopped by user.{C.RESET}")
            print(f"Signals logged to: {SIGNAL_LOG_FILE}")
            break


def main():  # noqa: PLW0603
    global REFRESH_INTERVAL
    parser = argparse.ArgumentParser(
        description='Indian Stock Live Trading Dashboard'
    )
    parser.add_argument(
        'symbol', nargs='?', default=None,
        help='NSE symbol (e.g. RELIANCE.NS). Leave blank for interactive prompt.'
    )
    parser.add_argument(
        'budget', nargs='?', type=float, default=None,
        help='Budget in INR (default: 500)'
    )
    parser.add_argument(
        '--no-backtest', action='store_true',
        help='Skip the 3-year backtest (faster startup)'
    )
    parser.add_argument(
        '--demo', action='store_true',
        help='Demo mode: run outside market hours (for testing)'
    )
    parser.add_argument(
        '--interval', type=int, default=None,
        help='Refresh interval in seconds (default: 60)'
    )
    args = parser.parse_args()

    if args.interval is not None:
        REFRESH_INTERVAL = args.interval

    # Interactive prompts if not provided
    symbol = args.symbol
    budget = args.budget

    if symbol is None:
        print(f"\n{C.CYAN}=== Indian Stock Live Dashboard ==={C.RESET}")
        symbol = input("Enter NSE symbol (e.g. RELIANCE.NS, INFY.NS, HDFCBANK.NS): ").strip().upper()
        if not symbol:
            symbol = 'RELIANCE.NS'
        if not symbol.endswith('.NS'):
            symbol = symbol + '.NS'

    if budget is None:
        try:
            budget = float(input("Enter budget in INR (default 500): ").strip() or '500')
        except Exception:
            budget = 500.0

    run_dashboard(
        symbol=symbol,
        budget=budget,
        backtest=not args.no_backtest,
        demo_mode=args.demo
    )


if __name__ == '__main__':
    main()
