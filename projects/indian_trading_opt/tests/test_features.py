import unittest
import pandas as pd
import numpy as np

from projects.indian_trading_opt.features import generate_features
from projects.indian_trading_opt.tests.mock_data import generate_deterministic_data

class TestFeatures(unittest.TestCase):
    
    def setUp(self):
        # We generate a base dataframe to pass to feature generator
        self.base_data = generate_deterministic_data("RELIANCE.NS", "2023-01-01", "2023-12-31")
        # Add Ticker column to match download_stock_data output
        self.base_data['Ticker'] = 'RELIANCE.NS'
        self.base_data = self.base_data.reset_index() # puts Date as column

    # --- TIER 1: Feature Coverage (6 tests) ---
    
    def test_tier1_features_returns_dataframe(self):
        """Test that generate_features returns a pandas DataFrame."""
        config = {'sma': [10, 20]}
        df = generate_features(self.base_data, config)
        self.assertIsInstance(df, pd.DataFrame)
        
    def test_tier1_features_sma_crossover(self):
        """Test SMA columns are generated when specified in config."""
        config = {'sma': [10, 50], 'ema': [9, 21]}
        df = generate_features(self.base_data, config)
        self.assertIn('sma_10', df.columns)
        self.assertIn('sma_50', df.columns)
        self.assertIn('ema_9', df.columns)
        self.assertIn('ema_21', df.columns)
        
    def test_tier1_features_rsi(self):
        """Test RSI is calculated and column is present."""
        config = {'rsi': [14]}
        df = generate_features(self.base_data, config)
        self.assertIn('rsi_14', df.columns)
        
    def test_tier1_features_macd(self):
        """Test MACD indicators (macd, macd_signal, macd_hist) are generated."""
        config = {'macd': {'fast': 12, 'slow': 26, 'signal': 9}}
        df = generate_features(self.base_data, config)
        self.assertIn('macd', df.columns)
        self.assertIn('macd_signal', df.columns)
        self.assertIn('macd_hist', df.columns)
        
    def test_tier1_features_bollinger_bands(self):
        """Test Bollinger Bands (upper, lower, middle) are generated."""
        config = {'bollinger': {'period': 20, 'std_dev': 2}}
        df = generate_features(self.base_data, config)
        self.assertIn('bollinger_mid', df.columns)
        self.assertIn('bollinger_upper', df.columns)
        self.assertIn('bollinger_lower', df.columns)
        
    def test_tier1_features_multiple_indicators(self):
        """Test that configuring multiple indicator types generates all columns."""
        config = {
            'sma': [10],
            'rsi': [14],
            'macd': {'fast': 12, 'slow': 26, 'signal': 9},
            'bollinger': {'period': 20, 'std_dev': 2}
        }
        df = generate_features(self.base_data, config)
        cols = ['sma_10', 'rsi_14', 'macd', 'bollinger_upper']
        for col in cols:
            self.assertIn(col, df.columns)

    # --- TIER 2: Boundary & Edge (6 tests) ---
    
    def test_tier2_features_empty_dataframe(self):
        """Test that passing an empty DataFrame raises ValueError."""
        empty_df = pd.DataFrame()
        config = {'sma': [10]}
        with self.assertRaises(ValueError):
            generate_features(empty_df, config)
            
    def test_tier2_features_missing_columns(self):
        """Test that passing a DataFrame missing required Close column raises ValueError."""
        bad_df = self.base_data.drop(columns=['Close'])
        config = {'sma': [10]}
        with self.assertRaises(ValueError):
            generate_features(bad_df, config)
            
    def test_tier2_features_invalid_config_format(self):
        """Test that providing invalid configuration format raises ValueError."""
        # Non-dict config
        with self.assertRaises(ValueError):
            generate_features(self.base_data, ["sma", 10])
            
    def test_tier2_features_insufficient_rows_for_period(self):
        """Test that providing data with fewer rows than looking back period raises ValueError."""
        short_df = self.base_data.head(5)
        config = {'sma': [50]} # 50-day SMA on 5 rows
        with self.assertRaises(ValueError):
            generate_features(short_df, config)
            
    def test_tier2_features_invalid_indicator_type(self):
        """Test that requesting an unsupported indicator type raises ValueError."""
        config = {'unsupported_indicator_xyz': [10]}
        with self.assertRaises(ValueError):
            generate_features(self.base_data, config)
            
    def test_tier2_features_negative_period(self):
        """Test that requesting a negative or zero period raises ValueError."""
        config = {'sma': [-10]}
        with self.assertRaises(ValueError):
            generate_features(self.base_data, config)
