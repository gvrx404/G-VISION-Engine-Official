import unittest

from metrics import compare_frames, compare_gpu, cpu_report_metrics, frame_metrics


class MetricsTests(unittest.TestCase):
    def test_percentiles_and_hitches(self):
        result = frame_metrics(list(range(1, 101)), 95)
        self.assertEqual(result["p50_ms"], 50.5)
        self.assertEqual(result["p95_ms"], 95)
        self.assertEqual(result["p99_ms"], 99)
        self.assertEqual(result["hitches"], 5)

    def test_regression_and_incompatible_metadata(self):
        baseline = dict(workload="test", machine="fixture", os="test", build="release",
                        hitch_ms=10, frame_ms=[1] * 10)
        current = dict(baseline, frame_ms=[2] * 10)
        self.assertFalse(compare_frames(current, baseline, 1.1)["pass"])
        self.assertTrue(compare_frames(baseline, baseline, 1.1)["pass"])
        with self.assertRaises(ValueError):
            compare_frames(dict(current, machine="other"), baseline, 1.1)

    def test_invalid_samples(self):
        for samples in ([0] * 5, [float("nan")] * 5, [True] * 5, [1]):
            with self.assertRaises(ValueError):
                frame_metrics(samples, 10)

    def test_absolute_cpu_tolerance_handles_microsecond_noise(self):
        baseline = dict(workload="test", machine="fixture", os="test", build="release",
                        hitch_ms=10, frame_ms=[0.01] * 10)
        current = dict(baseline, frame_ms=[0.0204] * 10)
        self.assertFalse(compare_frames(current, baseline, 2)["pass"])
        self.assertTrue(compare_frames(current, baseline, 2, 0.015)["pass"])
        self.assertFalse(compare_frames(dict(baseline, frame_ms=[0.03] * 10), baseline, 2, 0.015)["pass"])
        with self.assertRaises(ValueError):
            compare_frames(current, baseline, 2, -1)

    def test_repeated_cpu_runs_use_median_percentiles(self):
        baseline = dict(workload="test", machine="fixture", os="test", build="release",
                        hitch_ms=10, frame_ms=[1] * 10)
        current = dict(baseline, cpu_runs=[[1] * 10, [1.1] * 10, [9] * 10])
        self.assertEqual(cpu_report_metrics(current)["p50_ms"], 1.1)
        self.assertTrue(compare_frames(current, baseline, 1.2)["pass"])
        self.assertFalse(compare_frames(dict(current, cpu_runs=[[2] * 10] * 3), baseline, 1.2)["pass"])
        with self.assertRaises(ValueError):
            cpu_report_metrics(dict(current, cpu_runs=[]))

    def test_gpu_comparison_requires_matching_adapter_and_timestamps(self):
        baseline = dict(workload="scene", adapter="gpu", cpu_submit_ms=[1] * 10, gpu_pass_ms=[1] * 10)
        self.assertFalse(compare_gpu(dict(baseline, gpu_pass_ms=[2] * 10), baseline, 10, 1.5)["pass"])
        with self.assertRaises(ValueError):
            compare_gpu(dict(baseline, adapter="other"), baseline, 10, 1.5)
        with self.assertRaises(ValueError):
            compare_gpu(dict(baseline, gpu_pass_ms=None), baseline, 10, 1.5)


if __name__ == "__main__":
    unittest.main()
