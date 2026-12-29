import unittest

from aggregate_play_session_report import aggregate_reports
from play_session_fixtures import SAMPLE_LOG
from play_session_report import parse_report


class AggregatePlaySessionReportTests(unittest.TestCase):
    def setUp(self):
        first = parse_report(SAMPLE_LOG)
        second = parse_report(SAMPLE_LOG.replace("elapsed=74.8423ms", "elapsed=80.0000ms")
                              .replace("elapsed=80.2415ms", "elapsed=90.0000ms"))
        self.reports = [first, second]

    def test_aggregates_per_run_values_and_median(self):
        report = aggregate_reports(self.reports)
        box = report["workloads"]["box_runtime"]
        self.assertEqual(report["sample_count"], 2)
        self.assertEqual(box["measurements"]["elapsed_ms"]["minimum"], 74.8423)
        self.assertEqual(box["measurements"]["elapsed_ms"]["maximum"], 80.0)
        self.assertEqual(box["measurements"]["elapsed_ms"]["median"], 77.42115)
        self.assertEqual(report["workloads"]["traversal"]["delivery_ticks"], 1242)

    def test_rejects_incompatible_machine_identity(self):
        self.reports[1]["runner"]["cpu_name"] = "Other CPU"
        with self.assertRaisesRegex(ValueError, "runner identity changed"):
            aggregate_reports(self.reports)

    def test_rejects_changed_workload(self):
        self.reports[1]["workloads"]["traversal"]["ticks"] += 1
        with self.assertRaisesRegex(ValueError, "workload changed"):
            aggregate_reports(self.reports)

    def test_rejects_changed_delivery_result(self):
        self.reports[1]["workloads"]["traversal"]["score"] += 1
        with self.assertRaisesRegex(ValueError, "delivery result changed"):
            aggregate_reports(self.reports)

    def test_requires_multiple_samples(self):
        with self.assertRaisesRegex(ValueError, "At least two"):
            aggregate_reports(self.reports[:1])


if __name__ == "__main__":
    unittest.main()
