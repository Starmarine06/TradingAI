# E2E Test Infra: Indian Stock Market search, optimization, and live alerting framework

## Test Philosophy
The test suite is designed with an **opaque-box, requirement-driven** philosophy. The tests have no dependency on the internal implementation design of the modules. This ensures that refactoring the codebase does not break the tests, provided the requirement contracts remain satisfied.

The testing methodology includes:
- **Category-Partition Testing**: Dividing inputs into equivalence classes to ensure all categories of inputs are covered.
- **Boundary Value Analysis (BVA)**: Focusing on boundaries and edge cases of input ranges (e.g., extremely long dates, empty lists, connection failures).
- **Pairwise Combinatorial Testing**: Systematically testing cross-feature combinations to verify integration.
- **Real-World Workload Testing**: Running simulations of real-world scenarios like market crashes, sideways markets, and high volatility.

## Feature Inventory
The framework features are mapped directly to requirements and tracked across different testing tiers:

| # | Feature | Source (requirement) | Tier 1 | Tier 2 | Tier 3 |
|---|---------|----------------------|:------:|:------:|:------:|
| 1 | Multi-Year Data Downloader | ORIGINAL_REQUEST.md §R1 | 6 | 6 | ✓ |
| 2 | Feature & Indicator Generator | ORIGINAL_REQUEST.md §R2 | 6 | 6 | ✓ |
| 3 | Walk-Forward Optimizer | ORIGINAL_REQUEST.md §R3 | 6 | 6 | ✓ |
| 4 | Overfitting Prevention | ORIGINAL_REQUEST.md §R4 | 6 | 6 | ✓ |
| 5 | Live Alerting Dashboard | ORIGINAL_REQUEST.md §R5 | 6 | 6 | ✓ |

## Test Architecture

### Test Runner
The E2E test runner is executed using:
```bash
python projects/indian_trading_opt/tests/run_tests.py
```
It utilizes Python's `unittest.TestLoader.discover` to dynamically search for and run all tiered test suites. The test runner outputs a custom summary grouped by Tier and returns an exit code of `0` on success and `1` on any failure or error.

### Mocking & Isolation
To ensure test reliability and speed:
- **`yfinance` interception**: Calls to `yfinance.download` and Ticker history are fully intercepted using `unittest.mock.patch` to return structured deterministic mock data. No external network requests are made during testing.
- **Cross-Platform Audio Beeps**: The `winsound.Beep` function (native to Windows) is intercepted cross-platform. On non-Windows platforms, a mock `winsound` module is dynamically injected into the system modules to prevent execution failures while verifying beep triggers.

### Directory Layout
The tests reside within the project structure as follows:
```
projects/indian_trading_opt/
└── tests/
    ├── __init__.py
    ├── mock_data.py
    ├── run_tests.py
    ├── test_downloader.py
    ├── test_features.py
    ├── test_optimizer.py
    ├── test_dashboard.py
    └── test_integration.py
```

## Real-World Application Scenarios (Tier 4)
The test suite implements six end-to-end scenarios mimicking real production environments:

| # | Scenario | Features Exercised | Complexity |
|---|----------|--------------------|------------|
| 1 | Market Crash | F1, F2, F3, F4, F5 | High |
| 2 | Sideways Market | F2, F3, F4, F5 | Medium |
| 3 | High Volatility Whipsaw | F1, F5 | High |
| 4 | Multi-Ticker Portfolio Rebalance | F1, F3, F4 | High |
| 5 | Live vs Hist Consistency | F2, F5 | Medium |
| 6 | Long-Term No Trade | F3, F4, F5 | Low |
