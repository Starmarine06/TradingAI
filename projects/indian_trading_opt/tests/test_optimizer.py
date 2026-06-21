import unittest
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from projects.indian_trading_opt.optimizer import optimize_model
from projects.indian_trading_opt.tests.mock_data import generate_deterministic_data

class TestOptimizer(unittest.TestCase):
    
    def setUp(self):
        # We generate a base dataframe with 5 years of daily data (well over 750 rows and 3 years validation requirement)
        self.data = generate_deterministic_data("RELIANCE.NS", "2020-01-01", "2024-12-31")
        self.data = self.data.reset_index()
        # Create dummy target and indicators
        self.data['target'] = np.random.choice([0, 1], size=len(self.data))
        self.data['sma_10'] = self.data['Close'].rolling(10).mean()
        self.data['sma_50'] = self.data['Close'].rolling(50).mean()
        self.data['rsi_14'] = np.random.uniform(10, 90, size=len(self.data))
        self.data = self.data.dropna().reset_index(drop=True)
        
        self.models = [LogisticRegression(), RandomForestClassifier()]
        self.config = {
            'param_grid': {
                'LogisticRegression': {'C': [0.1, 1.0]},
                'RandomForestClassifier': {'n_estimators': [10, 50]}
            },
            'confidence_threshold': 0.5,
            'validation_years': 3
        }

    # --- TIER 1: Feature Coverage (6 tests) ---
    
    def test_tier1_optimizer_returns_dict(self):
        """Test that optimize_model returns a dictionary."""
        result = optimize_model(self.data, self.models, self.config)
        self.assertIsInstance(result, dict)
        
    def test_tier1_optimizer_contains_best_model(self):
        """Test that output contains 'best_model'."""
        result = optimize_model(self.data, self.models, self.config)
        self.assertIn('best_model', result)
        self.assertIsNotNone(result['best_model'])
        
    def test_tier1_optimizer_contains_metrics(self):
        """Test that output contains precision, recall, and accuracy."""
        result = optimize_model(self.data, self.models, self.config)
        for metric in ['accuracy', 'precision', 'recall']:
            self.assertIn(metric, result)
            self.assertIsInstance(result[metric], float)
            
    def test_tier1_optimizer_validation_dates(self):
        """Test that output contains validation start and end dates."""
        result = optimize_model(self.data, self.models, self.config)
        self.assertIn('validation_start', result)
        self.assertIn('validation_end', result)
        
    def test_tier1_optimizer_signal_counts(self):
        """Test that output contains the count of signals generated."""
        result = optimize_model(self.data, self.models, self.config)
        self.assertIn('signal_count', result)
        self.assertGreaterEqual(result['signal_count'], 0)
        
    def test_tier1_optimizer_parameters(self):
        """Test that output contains the selected model parameters."""
        result = optimize_model(self.data, self.models, self.config)
        self.assertIn('best_params', result)
        self.assertIsInstance(result['best_params'], dict)

    # --- TIER 2: Boundary & Edge (6 tests) ---
    
    def test_tier2_optimizer_insufficient_validation_duration(self):
        """Test that less than 3 years of validation data raises ValueError."""
        # Restrict data to only 2 years (approx 500 rows)
        short_data = self.data.head(500)
        with self.assertRaises(ValueError):
            optimize_model(short_data, self.models, self.config)
            
    def test_tier2_optimizer_insufficient_signals(self):
        """Test that generating fewer than 30 signals in validation raises ValueError."""
        # High confidence threshold that results in fewer than 30 signals
        strict_config = self.config.copy()
        strict_config['confidence_threshold'] = 0.999
        with self.assertRaises(ValueError):
            optimize_model(self.data, self.models, strict_config)
            
    def test_tier2_optimizer_empty_data(self):
        """Test that passing an empty DataFrame raises ValueError."""
        empty_df = pd.DataFrame()
        with self.assertRaises(ValueError):
            optimize_model(empty_df, self.models, self.config)
            
    def test_tier2_optimizer_empty_models(self):
        """Test that passing an empty list of models raises ValueError."""
        with self.assertRaises(ValueError):
            optimize_model(self.data, [], self.config)
            
    def test_tier2_optimizer_missing_required_indicators(self):
        """Test that a DataFrame missing required technical indicators raises ValueError."""
        # Drop indicator columns
        stripped_df = self.data[['Date', 'Close', 'target']]
        with self.assertRaises(ValueError):
            optimize_model(stripped_df, self.models, self.config)
            
    def test_tier2_optimizer_invalid_confidence_threshold(self):
        """Test that configuring a confidence threshold outside [0, 1] raises ValueError."""
        bad_config = self.config.copy()
        bad_config['confidence_threshold'] = 1.5 # Invalid threshold
        with self.assertRaises(ValueError):
            optimize_model(self.data, self.models, bad_config)
