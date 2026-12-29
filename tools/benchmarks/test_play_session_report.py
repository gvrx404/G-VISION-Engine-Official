import unittest

from play_session_fixtures import SAMPLE_LOG
from play_session_report import parse_report


class PlaySessionReportTests(unittest.TestCase):
    def test_parses_machine_and_both_workloads(self):
        report = parse_report(SAMPLE_LOG)
        self.assertEqual(report["runner"]["cpu_name"], "AMD Ryzen 5 7600X 6-Core Processor")
        self.assertEqual(report["runner"]["os_build"], "26300")
        self.assertEqual(report["workloads"]["box_runtime"]["ns_per_tick"], 18272)
        self.assertEqual(report["workloads"]["traversal"]["delivery_ticks"], 1242)

    def test_machine_metadata_can_be_missing_for_older_logs(self):
        report = parse_report("\n".join(line for line in SAMPLE_LOG.splitlines() if not any(
            line.startswith(prefix) for prefix in ("Runner image:", "Name ", "NumberOfCores", "NumberOfLogicalProcessors", "Caption", "Version", "BuildNumber", "OSArchitecture")
        )))
        self.assertIsNone(report["runner"]["cpu_name"])
        self.assertEqual(report["workloads"]["traversal"]["score"], 5354)

    def test_requires_both_workloads(self):
        with self.assertRaisesRegex(ValueError, "both workload summaries"):
            parse_report(SAMPLE_LOG.splitlines()[0])

    def test_rejects_duplicate_workloads(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_report(SAMPLE_LOG + SAMPLE_LOG.splitlines()[-1] + "\n")

    def test_rejects_invalid_measurement(self):
        invalid = SAMPLE_LOG.replace("elapsed=74.8423ms", "elapsed=0ms")
        with self.assertRaisesRegex(ValueError, "Invalid box_runtime"):
            parse_report(invalid)

    def test_rejects_impossible_delivery_results(self):
        invalid_integrity = SAMPLE_LOG.replace("integrity=100%", "integrity=101%")
        with self.assertRaisesRegex(ValueError, "Invalid traversal delivery results"):
            parse_report(invalid_integrity)
        missing_result = SAMPLE_LOG.replace(", delivery_ticks=1242, score=5354, integrity=100%", "")
        with self.assertRaisesRegex(ValueError, "missing delivery results"):
            parse_report(missing_result)

    def test_converts_duration_debug_units_to_microseconds(self):
        milliseconds = parse_report(SAMPLE_LOG.replace("worst_tick=46.80µs", "worst_tick=3.58ms"))
        nanoseconds = parse_report(SAMPLE_LOG.replace("worst_tick=46.80µs", "worst_tick=500ns"))
        self.assertEqual(milliseconds["workloads"]["box_runtime"]["worst_tick_us"], 3580.0)
        self.assertEqual(nanoseconds["workloads"]["box_runtime"]["worst_tick_us"], 0.5)


if __name__ == "__main__":
    unittest.main()
