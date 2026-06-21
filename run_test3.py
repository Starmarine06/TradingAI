#!/usr/bin/env python3
"""
Test script to run the trading dashboard logic with hardcoded values.
"""
import sys
sys.path.insert(0, '.')

import builtins

call_count = 0
def mock_input(prompt=None):
    global call_count
    call_count += 1
    try:
        if prompt:
            print(prompt, end='', flush=True)
        print(f"[DEBUG mock_input] call {call_count}, prompt: {prompt!r}")
        if call_count == 1:
            val = 'YESBANK'
        elif call_count == 2:
            val = '500'
        else:
            val = ''
        print(f"[DEBUG mock_input] returning: {val!r}")
        return val
    except Exception as e:
        print(f"[ERROR mock_input] exception: {e}")
        import traceback
        traceback.print_exc()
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