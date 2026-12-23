import unittest
from world_stream_gate import validate


class WorldStreamGateTests(unittest.TestCase):
    def setUp(self):
        self.report = dict(regions_per_side=24, laps=2, frames=1152, span_m=1536,
                           paced=True, prefetch=True, missing_center=0, hitches=0,
                           peak_regions=16, p95_work_ms=0.2)

    def test_accepts_valid_report(self):
        self.assertEqual(validate(self.report, 24, 2, 4.0, 25), [])

    def test_rejects_missing_nonfinite_and_over_budget_metrics(self):
        for key, value in [("p95_work_ms", float("nan")), ("hitches", 1),
                           ("missing_center", 1), ("peak_regions", 26), ("paced", False)]:
            with self.subTest(key=key):
                report = dict(self.report, **{key: value})
                self.assertTrue(validate(report, 24, 2, 4.0, 25))
        del self.report["p95_work_ms"]
        self.assertTrue(validate(self.report, 24, 2, 4.0, 25))


if __name__ == "__main__":
    unittest.main()
