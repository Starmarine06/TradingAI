@echo off
echo ============================================================
echo   🇮🇳  BACKTEST — Walk-Forward Validation  🇮🇳
echo   Tests accuracy across multiple Indian stocks (3 years)
echo ============================================================
echo.
cd /d "%~dp0"
python backtest_walkforward.py
pause
