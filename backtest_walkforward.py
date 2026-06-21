#!/usr/bin/env python3
"""
Walk-forward backtest across multiple Indian stocks.
Tests multiple stocks at various confidence thresholds.
Sweeps threshold from 0.65 to 0.85 to find best accuracy.
"""
import sys
import os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from indian_trading_engine import walk_forward_backtest
import json

# Top Indian stocks to test
stocks = [
    "KOTAKBANK.NS",
    "RELIANCE.NS",
    "INFY.NS",
    "HDFCBANK.NS",
    "TCS.NS",
    "ICICIBANK.NS",
    "BHARTIARTL.NS",
    "HINDUNILVR.NS",
    "ITC.NS",
    "AXISBANK.NS",
]

# We sweep thresholds to find highest accuracy
thresholds = [0.62, 0.65, 0.68, 0.70, 0.72, 0.75, 0.78, 0.80]

all_results = []

print("=" * 70)
print("WALK-FORWARD BACKTEST -- 3 YEARS -- CONFIDENCE SWEEP")
print("=" * 70)

best_overall = []

for sym in stocks:
    print(f"\n--- {sym} ---")
    best_acc   = 0.0
    best_th    = 0.0
    best_nsig  = 0
    best_result= None

    for th in thresholds:
        acc, n_sig, rdf = walk_forward_backtest(
            sym, years=3, confidence=th,
            min_signals=10, verbose=False
        )
        if acc is not None and n_sig >= 10:
            status = "TARGET" if acc >= 0.80 else ("GOOD" if acc >= 0.70 else "LOW")
            print(f"  th={th:.2f} | acc={acc:.2%} | signals={n_sig:3d}  [{status}]")
            if acc > best_acc:
                best_acc   = acc
                best_th    = th
                best_nsig  = n_sig
                best_result = {'symbol': sym, 'accuracy': acc, 'signals': n_sig,
                               'threshold': th, 'status': status}
        else:
            print(f"  th={th:.2f} | acc=N/A   | signals={n_sig:3d}  [SKIP - too few]")

    if best_result:
        all_results.append(best_result)
        flag = "[OK ]" if best_acc >= 0.80 else ("[GOD]" if best_acc >= 0.70 else "[LOW]")
        print(f"  BEST: {flag} th={best_th:.2f} -> {best_acc:.2%} over {best_nsig} signals")
    else:
        all_results.append({'symbol': sym, 'accuracy': None, 'signals': 0,
                            'threshold': None, 'status': 'NO_DATA'})

# Summary
print("\n" + "=" * 70)
print("SUMMARY -- BEST CONFIGURATION PER STOCK")
print("=" * 70)
print(f"{'Symbol':<20} {'Accuracy':>10} {'Signals':>10} {'Threshold':>12} {'Status':>10}")
print("-" * 65)

for r in sorted(all_results, key=lambda x: x['accuracy'] or 0, reverse=True):
    acc_str = f"{r['accuracy']:.2%}" if r['accuracy'] is not None else "N/A"
    th_str  = f"{r['threshold']:.2f}"  if r['threshold']  is not None else "N/A"
    flag = "[>=80%]" if (r['accuracy'] or 0) >= 0.80 else ("[>=70%]" if (r['accuracy'] or 0) >= 0.70 else "[<70%] ")
    print(f"{r['symbol']:<20} {acc_str:>10} {r['signals']:>10} {th_str:>12} {flag}")

# Save
with open('backtest_walkforward_results.json', 'w', encoding='utf-8') as f:
    json.dump(all_results, f, indent=2)
print("\nResults saved to backtest_walkforward_results.json")
print("\nDONE.")
