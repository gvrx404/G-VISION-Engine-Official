import unittest

from play_session_report import parse_report


LOG = """Runner image: windows-2022
Name                      : AMD Ryzen 5 7600X 6-Core Processor
NumberOfCores             : 6
NumberOfLogicalProcessors : 12
Caption        : Windows 11 Pro
Version        : 10.0.26300
BuildNumber    : 26300
OSArchitecture : 64-bit
PlaySession box-runtime baseline: objects=128, ticks=4096, elapsed=74.8423ms, ns/tick=18272, worst_tick=46.80µs, ticks/s=54728
PlaySession traversal workload: objects=128, ticks=4096, elapsed=80.2415ms, ns/tick=19590, worst_tick=132.50µs, ticks/s=51046, delivery_ticks=1242, score=5354, integrity=100%
"""


class PlaySessionReportTests(unittest.TestCase):
    def test_parses_machine_and_both_workloads(self):
        report = parse_report(LOG)
        self.assertEqual(report["runner"]["cpu_name"], "AMD Ryzen 5 7600X 6-Core Processor")
        self.assertEqual(report["runner"]["os_build"], "26300")
        self.assertEqual(report["workloads"]["box_runtime"]["ns_per_tick"], 18272)
        self.assertEqual(report["workloads"]["traversal"]["delivery_ticks"], 1242)

    def test_machine_metadata_can_be_missing_for_older_logs(self):
        report = parse_report("\n".join(line for line in LOG.splitlines() if not any(
            line.startswith(prefix) for prefix in ("Runner image:", "Name ", "NumberOfCores", "NumberOfLogicalProcessors", "Caption", "Version", "BuildNumber", "OSArchitecture")
        )))
        self.assertIsNone(report["runner"]["cpu_name"])
        self.assertEqual(report["workloads"]["traversal"]["score"], 5354)

    def test_requires_both_workloads(self):
        with self.assertRaisesRegex(ValueError, "both workload summaries"):
            parse_report(LOG.splitlines()[0])

    def test_rejects_duplicate_workloads(self):
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            parse_report(LOG + LOG.splitlines()[-1] + "\n")

    def test_rejects_invalid_measurement(self):
        invalid = LOG.replace("elapsed=74.8423ms", "elapsed=0ms")
        with self.assertRaisesRegex(ValueError, "Invalid box_runtime"):
            parse_report(invalid)

    def test_rejects_impossible_delivery_results(self):
        invalid_integrity = LOG.replace("integrity=100%", "integrity=101%")
        with self.assertRaisesRegex(ValueError, "Invalid traversal delivery results"):
            parse_report(invalid_integrity)
        missing_result = LOG.replace(", delivery_ticks=1242, score=5354, integrity=100%", "")
        with self.assertRaisesRegex(ValueError, "missing delivery results"):
            parse_report(missing_result)


if __name__ == "__main__":
    unittest.main()
