#!/usr/bin/env python3
"""
Test script to run the trading dashboard logic with hardcoded values.
"""
import sys
sys.path.insert(0, '.')

import builtins

# Mock input to return our values
inputs = iter(['YESBANK', '500'])
def mock_input(prompt=None):
    if prompt:
        print(prompt, end='', flush=True)
    try:
        val = next(inputs)
        print(f"[DEBUG mock_input] returning: {val!r}")
        return val
    except StopIteration:
        print("[DEBUG mock_input] StopIteration, returning empty string")
        return ''

builtins.input = mock_input

# Now import and run main
from trading_dashboard import main

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"[ERROR] Exception in main: {e}")
        import traceback
        traceback.print_exc()