import unittest
from corridor_traversal_gate import validate


class CorridorTraversalGateTests(unittest.TestCase):
    def setUp(self):
        self.report = dict(side=4, steps_per_cell=4, span_m=256, velocity_prefetch=True,
                           corridor_prefetch=True, guard_traversal=True, reached_end=True,
                           pass_=True, missing_terrain=0, collision_misses=0, p95_wall_ms=0.2,
                           max_wall_ms=1.5, elapsed_ms=200., measured_frames=100)
        self.report["pass"] = self.report.pop("pass_")

    def test_valid_report(self):
        self.assertEqual(validate(self.report, 4, 4), [])

    def test_rejects_invalid_metrics_and_modes(self):
        for key, value in [("corridor_prefetch", False), ("reached_end", False),
                           ("collision_misses", 1), ("p95_wall_ms", float("nan")),
                           ("measured_frames", 0), ("guard_traversal", 1)]:
            with self.subTest(key=key):
                self.assertTrue(validate(dict(self.report, **{key: value}), 4, 4))


if __name__ == "__main__":
    unittest.main()
