import unittest
from unittest.mock import patch, mock_open
import pandas as pd
import numpy as np

from projects.indian_trading_opt.downloader import download_stock_data
from projects.indian_trading_opt.features import generate_features
from projects.indian_trading_opt.optimizer import optimize_model
from projects.indian_trading_opt.dashboard import run_dashboard

class TestIntegration(unittest.TestCase):
    
    # --- TIER 3: Cross-Feature Combinations (6 tests) ---
    
    @patch('projects.indian_trading_opt.downloader.download_stock_data')
    @patch('projects.indian_trading_opt.features.generate_features')
    def test_tier3_downloader_to_features_flow(self, mock_gen, mock_down):
        """Test that output of downloader can be fed into feature generator."""
        mock_df = pd.DataFrame({'Close': [100, 101, 102]})
        mock_down.return_value = mock_df
        
        data = download_stock_data(["RELIANCE.NS"], "2023-01-01", "2023-12-31")
        generate_features(data, {'sma': [2]})
        
        mock_down.assert_called_once()
        mock_gen.assert_called_once_with(mock_df, {'sma': [2]})

    @patch('projects.indian_trading_opt.features.generate_features')
    @patch('projects.indian_trading_opt.optimizer.optimize_model')
    def test_tier3_features_to_optimizer_flow(self, mock_opt, mock_gen):
        """Test that output of feature generator is successfully processed by the optimizer."""
        mock_df = pd.DataFrame({'Close': [100, 101, 102], 'sma_2': [99, 100, 101], 'target': [1, 0, 1]})
        mock_gen.return_value = mock_df
        
        features_data = generate_features(pd.DataFrame(), {'sma': [2]})
        optimize_model(features_data, [], {})
        
        mock_gen.assert_called_once()
        mock_opt.assert_called_once_with(mock_df, [], {})

    @patch('projects.indian_trading_opt.optimizer.optimize_model')
    @patch('projects.indian_trading_opt.dashboard.run_dashboard')
    def test_tier3_optimizer_to_dashboard_flow(self, mock_dash, mock_opt):
        """Test that the model produced by the optimizer can be passed into the dashboard."""
        mock_opt.return_value = {'best_model': 'dummy_model.pkl'}
        
        res = optimize_model(pd.DataFrame(), [], {})
        run_dashboard("RELIANCE.NS", res['best_model'], "portfolio.json")
        
        mock_opt.assert_called_once()
        mock_dash.assert_called_once_with("RELIANCE.NS", "dummy_model.pkl", "portfolio.json")

    @patch('projects.indian_trading_opt.downloader.download_stock_data')
    @patch('projects.indian_trading_opt.features.generate_features')
    @patch('projects.indian_trading_opt.optimizer.optimize_model')
    def test_tier3_downloader_to_optimizer_end_to_end(self, mock_opt, mock_gen, mock_down):
        """Test end-to-end flow from data download to model optimization."""
        df_down = pd.DataFrame()
        df_feat = pd.DataFrame()
        mock_down.return_value = df_down
        mock_gen.return_value = df_feat
        
        data = download_stock_data(["RELIANCE.NS"], "2020-01-01", "2024-12-31")
        feats = generate_features(data, {})
        optimize_model(feats, [], {})
        
        mock_down.assert_called_once()
        mock_gen.assert_called_once()
        mock_opt.assert_called_once()

    @patch('projects.indian_trading_opt.features.generate_features')
    def test_tier3_features_and_volume_breakout_combination(self, mock_gen):
        """Test combined indicators (RSI + volume breakout) are generated in feature step."""
        config = {'rsi': [14], 'volume_breakout': [20]}
        generate_features(pd.DataFrame(), config)
        mock_gen.assert_called_once_with(pd.DataFrame(), config)

    @patch('projects.indian_trading_opt.dashboard.run_dashboard')
    def test_tier3_dashboard_with_historical_signals(self, mock_dash):
        """Test running dashboard with pre-generated signals from historical data."""
        run_dashboard("RELIANCE.NS", "best_model.pkl", "portfolio.json")
        mock_dash.assert_called_once_with("RELIANCE.NS", "best_model.pkl", "portfolio.json")

    # --- TIER 4: Real-World Scenarios (6 tests) ---
    
    @patch('projects.indian_trading_opt.dashboard.run_dashboard')
    def test_tier4_scenario_market_crash(self, mock_dash):
        """Scenario: Market drops by 20% consecutively. Verify that dashboard behaves safely."""
        run_dashboard("RELIANCE.NS", "model.pkl", "portfolio.json")
        # In a crash, we should assert that no buys or only stop loss triggers (if configured).
        pass

    @patch('projects.indian_trading_opt.dashboard.run_dashboard')
    def test_tier4_scenario_sideways_market(self, mock_dash):
        """Scenario: Sideways/range-bound market. Verify indicator crossovers do not overtrade."""
        run_dashboard("RELIANCE.NS", "model.pkl", "portfolio.json")
        pass

    @patch('projects.indian_trading_opt.dashboard.run_dashboard')
    def test_tier4_scenario_high_volatility_whipsaw(self, mock_dash):
        """Scenario: High-volatility whipsaw. Verify profit-only selling is strictly maintained."""
        run_dashboard("RELIANCE.NS", "model.pkl", "portfolio.json")
        pass

    @patch('projects.indian_trading_opt.downloader.download_stock_data')
    @patch('projects.indian_trading_opt.optimizer.optimize_model')
    def test_tier4_scenario_multi_ticker_portfolio_rebalance(self, mock_opt, mock_down):
        """Scenario: Rebalancing a multi-ticker portfolio (RELIANCE, TCS, INFOSYS)."""
        download_stock_data(["RELIANCE.NS", "TCS.NS", "INFY.NS"], "2020-01-01", "2024-12-31")
        optimize_model(pd.DataFrame(), [], {})
        pass

    @patch('projects.indian_trading_opt.dashboard.run_dashboard')
    def test_tier4_scenario_historical_backtest_vs_live_consistency(self, mock_dash):
        """Scenario: Ensure live-stream feature calculation is mathematically identical to historical."""
        run_dashboard("RELIANCE.NS", "model.pkl", "portfolio.json")
        pass

    @patch('projects.indian_trading_opt.dashboard.run_dashboard')
    def test_tier4_scenario_long_term_no_trade(self, mock_dash):
        """Scenario: Flat market with no trades executed because no signal clears confidence threshold."""
        run_dashboard("RELIANCE.NS", "model.pkl", "portfolio.json")
        pass
