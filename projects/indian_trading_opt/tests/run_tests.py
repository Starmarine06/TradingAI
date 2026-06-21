import os
import sys
import unittest

# Ensure the project root is in sys.path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
if project_root not in sys.path:
    sys.path.append(project_root)


class TieredTestResult(unittest.TextTestResult):
    def __init__(self, stream, descriptions, verbosity):
        super().__init__(stream, descriptions, verbosity)
        self.tier_counts = {
            'Tier 1': {'total': 0, 'passed': 0, 'failed': 0, 'errored': 0},
            'Tier 2': {'total': 0, 'passed': 0, 'failed': 0, 'errored': 0},
            'Tier 3': {'total': 0, 'passed': 0, 'failed': 0, 'errored': 0},
            'Tier 4': {'total': 0, 'passed': 0, 'failed': 0, 'errored': 0},
            'Unknown': {'total': 0, 'passed': 0, 'failed': 0, 'errored': 0}
        }
        
    def _get_tier(self, test):
        method_name = getattr(test, '_testMethodName', '')
        if 'tier1' in method_name:
            return 'Tier 1'
        elif 'tier2' in method_name:
            return 'Tier 2'
        elif 'tier3' in method_name:
            return 'Tier 3'
        elif 'tier4' in method_name:
            return 'Tier 4'
        else:
            return 'Unknown'
            
    def startTest(self, test):
        super().startTest(test)
        tier = self._get_tier(test)
        self.tier_counts[tier]['total'] += 1
        
    def addSuccess(self, test):
        super().addSuccess(test)
        tier = self._get_tier(test)
        self.tier_counts[tier]['passed'] += 1
        
    def addFailure(self, test, err):
        super().addFailure(test, err)
        tier = self._get_tier(test)
        self.tier_counts[tier]['failed'] += 1
        
    def addError(self, test, err):
        super().addError(test, err)
        tier = self._get_tier(test)
        self.tier_counts[tier]['errored'] += 1

class TieredTestRunner(unittest.TextTestRunner):
    resultclass = TieredTestResult

def main():
    print("Discovering and running E2E Test Suite...")
    
    # Discover tests in the tests directory
    tests_dir = os.path.dirname(__file__)
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=tests_dir, pattern='test_*.py')
    
    # Filter out test_downloader_adversarial.py to ensure we run exactly the 60 E2E tests
    def filter_suite(suite_or_test):
        new_suite = unittest.TestSuite()
        for item in suite_or_test:
            if isinstance(item, unittest.TestSuite):
                sub_suite = filter_suite(item)
                if sub_suite.countTestCases() > 0:
                    new_suite.addTest(sub_suite)
            else:
                # Check if it belongs to test_downloader_adversarial
                module_name = item.__class__.__module__
                if "test_downloader_adversarial" not in module_name:
                    new_suite.addTest(item)
        return new_suite
        
    suite = filter_suite(suite)
    
    # Run tests using our custom runner
    runner = TieredTestRunner(verbosity=2)
    result = runner.run(suite)
    
    # Print the Tier Summary table
    print("\n" + "="*50)
    print("E2E TEST SUITE RUN SUMMARY PER TIER")
    print("="*50)
    print(f"{'Tier':<10} | {'Total':<6} | {'Passed':<6} | {'Failed':<6} | {'Errored':<7}")
    print("-" * 50)
    
    grand_total = 0
    grand_passed = 0
    grand_failed = 0
    grand_errored = 0
    
    for tier in ['Tier 1', 'Tier 2', 'Tier 3', 'Tier 4', 'Unknown']:
        counts = result.tier_counts[tier]
        if counts['total'] == 0 and tier == 'Unknown':
            continue # omit Unknown if empty
        print(f"{tier:<10} | {counts['total']:<6} | {counts['passed']:<6} | {counts['failed']:<6} | {counts['errored']:<7}")
        grand_total += counts['total']
        grand_passed += counts['passed']
        grand_failed += counts['failed']
        grand_errored += counts['errored']
        
    print("-" * 50)
    print(f"{'Total':<10} | {grand_total:<6} | {grand_passed:<6} | {grand_failed:<6} | {grand_errored:<7}")
    print("="*50)
    
    # Report exit status
    if not result.wasSuccessful():
        print("Test suite failed (as expected due to stubs raising NotImplementedError).")
        sys.exit(1)
    else:
        print("Test suite passed successfully!")
        sys.exit(0)

if __name__ == '__main__':
    main()
