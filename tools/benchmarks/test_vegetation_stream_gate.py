import unittest
from vegetation_stream_gate import validate


class VegetationGateTests(unittest.TestCase):
    def setUp(self):
        self.report = dict(workload="vegetation_stream_v1", regions=81, budget=2, trials=5,
                           updates=205, median_total_ms=3.5, p95_update_ms=0.1,
                           peak_update_ms=0.2, terrain_bytes=81 * 17 * 17 * 9)

    def test_valid(self):
        self.assertEqual(validate(self.report, 4, 2, 5, 1.0), [])

    def test_invalid_metrics_and_workload(self):
        for key, value in [("p95_update_ms", float("nan")), ("updates", 204),
                           ("peak_update_ms", 0.01), ("terrain_bytes", 0), ("regions", True)]:
            with self.subTest(key=key):
                self.assertTrue(validate(dict(self.report, **{key: value}), 4, 2, 5))
        self.assertTrue(validate(self.report, 4, 2, 5, 0.05))
        del self.report["median_total_ms"]
        self.assertTrue(validate(self.report, 4, 2, 5))


if __name__ == "__main__":
    unittest.main()
