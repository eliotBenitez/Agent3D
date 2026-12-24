"""Unit tests for the LLM/VLM benchmark harness."""

import sys
import unittest
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

from benchmark_llm import TASKS, format_report, run_benchmark


class TestBenchmarkHarness(unittest.TestCase):
    def test_mock_provider_passes_all_tasks(self):
        report = run_benchmark("mock")
        self.assertEqual(report["provider"], "mock")
        self.assertEqual(report["total"], len(TASKS))
        self.assertEqual(report["json_valid"], len(TASKS))
        self.assertEqual(report["schema_valid"], len(TASKS))
        self.assertEqual(report["geometry_verified"], len(TASKS))
        self.assertEqual(report["first_try_pass"], len(TASKS))
        self.assertEqual(report["pass_rate"], 1.0)
        table = format_report(report)
        self.assertIn("Provider: mock", table)
        self.assertIn("joint_color_param", table)

    def test_local_provider_runs_and_reports_metrics(self):
        report = run_benchmark("local")
        self.assertEqual(report["provider"], "local")
        self.assertEqual(report["total"], len(TASKS))
        self.assertGreaterEqual(report["first_try_pass"], 3)
        self.assertIn("median_latency_ms", report)


if __name__ == "__main__":
    unittest.main()
