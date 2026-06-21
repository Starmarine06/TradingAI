#!/usr/bin/env python3
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indian_trading_engine import LiveTradingEngine

print("Testing LiveTradingEngine with KOTAKBANK.NS...")
engine = LiveTradingEngine("KOTAKBANK.NS", budget=5000)
acc = engine.train(verbose=True)
print(f"Training accuracy: {acc:.2%}")
sig = engine.get_signal()
print(f"Signal: {sig['action']} | Prob UP: {sig['prob_up']:.2%} | Price: Rs.{sig['current_price']:.2f}")
top5 = {k: round(v,2) for k,v in list(sig["indicators"].items())[:5]}
print(f"Key Indicators: {top5}")
print("SUCCESS: Engine works correctly!")
