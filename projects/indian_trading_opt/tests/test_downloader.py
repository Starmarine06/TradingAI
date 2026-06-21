"""
projects/indian_trading_opt/tests/test_downloader.py
Author: Downloader Implementer
Description: Unit tests for Stock Data Downloader rewritten to standard unittest format.
"""
import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
from projects.indian_trading_opt.downloader import download_stock_data

# Define mock date range
MOCK_DATES = pd.date_range("2026-01-01", "2026-01-05")

class TestDownloader(unittest.TestCase):

    # --- TIER 1: Feature Coverage (6 tests) ---

    @patch('yfinance.download')
    def test_tier1_single_ticker_download_dataframe_structure(self, mock_yf_download):
        """Test downloading a single valid ticker and verify return type and RangeIndex."""
        df_single = pd.DataFrame(
            {
                'Open': [100.0, 101.0, 102.0, 103.0, 104.0],
                'High': [105.0, 106.0, 107.0, 108.0, 109.0],
                'Low': [95.0, 96.0, 97.0, 98.0, 99.0],
                'Close': [102.0, 103.0, 104.0, 105.0, 106.0],
                'Volume': [1000.0, 1100.0, 1200.0, 1300.0, 1400.0]
            },
            index=MOCK_DATES
        )
        mock_yf_download.return_value = df_single

        result = download_stock_data(["RELIANCE.NS"], "2026-01-01", "2026-01-05")

        self.assertIsInstance(result, pd.DataFrame)
        self.assertIsInstance(result.index, pd.RangeIndex)
        self.assertEqual(result.shape, (5, 7))

    @patch('yfinance.download')
    def test_tier1_single_ticker_download_columns(self, mock_yf_download):
        """Test downloading a single valid ticker and verify columns match the expected schema."""
        df_single = pd.DataFrame(
            {
                'Open': [100.0, 101.0, 102.0, 103.0, 104.0],
                'High': [105.0, 106.0, 107.0, 108.0, 109.0],
                'Low': [95.0, 96.0, 97.0, 98.0, 99.0],
                'Close': [102.0, 103.0, 104.0, 105.0, 106.0],
                'Volume': [1000.0, 1100.0, 1200.0, 1300.0, 1400.0]
            },
            index=MOCK_DATES
        )
        mock_yf_download.return_value = df_single

        result = download_stock_data(["RELIANCE.NS"], "2026-01-01", "2026-01-05")
        
        expected_cols = ['Date', 'Ticker', 'Open', 'High', 'Low', 'Close', 'Volume']
        self.assertEqual(list(result.columns), expected_cols)

    @patch('yfinance.download')
    def test_tier1_single_ticker_download_values(self, mock_yf_download):
        """Test downloading a single valid ticker and verify correctness of reshaped values."""
        df_single = pd.DataFrame(
            {
                'Open': [100.0, 101.0, 102.0, 103.0, 104.0],
                'High': [105.0, 106.0, 107.0, 108.0, 109.0],
                'Low': [95.0, 96.0, 97.0, 98.0, 99.0],
                'Close': [102.0, 103.0, 104.0, 105.0, 106.0],
                'Volume': [1000.0, 1100.0, 1200.0, 1300.0, 1400.0]
            },
            index=MOCK_DATES
        )
        mock_yf_download.return_value = df_single

        result = download_stock_data(["RELIANCE.NS"], "2026-01-01", "2026-01-05")

        self.assertTrue(all(result['Ticker'] == 'RELIANCE.NS'))
        self.assertEqual(list(result['Open']), [100.0, 101.0, 102.0, 103.0, 104.0])
        self.assertEqual(list(result['Close']), [102.0, 103.0, 104.0, 105.0, 106.0])

    @patch('yfinance.download')
    def test_tier1_multiple_tickers_download_shape(self, mock_yf_download):
        """Test downloading multiple valid tickers and verify output shape."""
        columns = pd.MultiIndex.from_product(
            [['Open', 'High', 'Low', 'Close', 'Volume'], ["RELIANCE.NS", "TCS.NS"]]
        )
        df_multi = pd.DataFrame(index=MOCK_DATES, columns=columns)
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            df_multi[(col, "RELIANCE.NS")] = [100.0, 101.0, 102.0, 103.0, 104.0]
            df_multi[(col, "TCS.NS")] = [200.0, 201.0, 202.0, 203.0, 204.0]
            
        mock_yf_download.return_value = df_multi

        result = download_stock_data(["RELIANCE.NS", "TCS.NS"], "2026-01-01", "2026-01-05")

        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(result.shape, (10, 7))

    @patch('yfinance.download')
    def test_tier1_multiple_tickers_download_content(self, mock_yf_download):
        """Test downloading multiple valid tickers and verify presence of all tickers."""
        columns = pd.MultiIndex.from_product(
            [['Open', 'High', 'Low', 'Close', 'Volume'], ["RELIANCE.NS", "TCS.NS"]]
        )
        df_multi = pd.DataFrame(index=MOCK_DATES, columns=columns)
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            df_multi[(col, "RELIANCE.NS")] = [100.0, 101.0, 102.0, 103.0, 104.0]
            df_multi[(col, "TCS.NS")] = [200.0, 201.0, 202.0, 203.0, 204.0]
            
        mock_yf_download.return_value = df_multi

        result = download_stock_data(["RELIANCE.NS", "TCS.NS"], "2026-01-01", "2026-01-05")

        self.assertEqual(set(result['Ticker']), {"RELIANCE.NS", "TCS.NS"})

    @patch('yfinance.download')
    def test_tier1_multiple_tickers_download_sorting(self, mock_yf_download):
        """Test downloading multiple valid tickers and verify chronological and alphabetical sorting."""
        columns = pd.MultiIndex.from_product(
            [['Open', 'High', 'Low', 'Close', 'Volume'], ["RELIANCE.NS", "TCS.NS"]]
        )
        df_multi = pd.DataFrame(index=MOCK_DATES, columns=columns)
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            df_multi[(col, "RELIANCE.NS")] = [100.0, 101.0, 102.0, 103.0, 104.0]
            df_multi[(col, "TCS.NS")] = [200.0, 201.0, 202.0, 203.0, 204.0]
            
        mock_yf_download.return_value = df_multi

        result = download_stock_data(["RELIANCE.NS", "TCS.NS"], "2026-01-01", "2026-01-05")

        reliance_df = result[result['Ticker'] == 'RELIANCE.NS']
        tcs_df = result[result['Ticker'] == 'TCS.NS']
        self.assertEqual(len(reliance_df), 5)
        self.assertEqual(len(tcs_df), 5)
        self.assertEqual(list(reliance_df['Open']), [100.0, 101.0, 102.0, 103.0, 104.0])
        self.assertEqual(list(tcs_df['Open']), [200.0, 201.0, 202.0, 203.0, 204.0])


    # --- TIER 2: Boundary & Edge (6 tests) ---

    @patch('yfinance.download')
    def test_tier2_empty_response(self, mock_yf_download):
        """Test that an empty DataFrame response from yfinance raises ValueError."""
        mock_yf_download.return_value = pd.DataFrame()
        
        with self.assertRaisesRegex(ValueError, "No data returned from yfinance for tickers"):
            download_stock_data(["INVALID_TICKER"], "2026-01-01", "2026-01-05")

    @patch('yfinance.download')
    def test_tier2_mixed_invalid_ticker(self, mock_yf_download):
        """Test that mixed tickers with an invalid ticker (returning NaN) raises ValueError."""
        columns = pd.MultiIndex.from_product(
            [['Open', 'High', 'Low', 'Close', 'Volume'], ["RELIANCE.NS", "INVALID_TICKER"]]
        )
        df_mixed = pd.DataFrame(index=MOCK_DATES, columns=columns)
        for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
            df_mixed[(col, "RELIANCE.NS")] = [100.0, 101.0, 102.0, 103.0, 104.0]
            df_mixed[(col, "INVALID_TICKER")] = np.nan
            
        mock_yf_download.return_value = df_mixed

        with self.assertRaisesRegex(ValueError, "(Required column 'Open' contains only NaN values for ticker 'INVALID_TICKER'|No valid trading data found for ticker 'INVALID_TICKER')"):
            download_stock_data(["RELIANCE.NS", "INVALID_TICKER"], "2026-01-01", "2026-01-05")

    def test_tier2_malformed_dates(self):
        """Test that malformed date formats raise ValueError."""
        with self.assertRaisesRegex(ValueError, "Invalid date format"):
            download_stock_data(["RELIANCE.NS"], "2026-01-99", "2026-01-05")
            
        with self.assertRaisesRegex(ValueError, "Invalid date format"):
            download_stock_data(["RELIANCE.NS"], "2026-01-01", "not-a-date")

    def test_tier2_chronological_mismatch(self):
        """Test that start_date after end_date raises ValueError."""
        with self.assertRaisesRegex(ValueError, "cannot be after end_date"):
            download_stock_data(["RELIANCE.NS"], "2026-01-05", "2026-01-01")

    def test_tier2_invalid_tickers_type(self):
        """Test that a non-list input for tickers raises ValueError."""
        with self.assertRaisesRegex(ValueError, "Tickers must be a list of strings"):
            download_stock_data("RELIANCE.NS", "2026-01-01", "2026-01-05")

    def test_tier2_invalid_tickers_content(self):
        """Test that empty tickers list or empty/whitespace tickers raise ValueError."""
        with self.assertRaisesRegex(ValueError, "Tickers list cannot be empty"):
            download_stock_data([], "2026-01-01", "2026-01-05")
            
        with self.assertRaisesRegex(ValueError, "All tickers must be non-empty strings"):
            download_stock_data(["RELIANCE.NS", ""], "2026-01-01", "2026-01-05")
