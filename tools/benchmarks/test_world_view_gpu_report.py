import unittest
from world_view_gpu_report import summarize, summarize_runs, compare


class WorldViewGpuReportTests(unittest.TestCase):
    def setUp(self):
        self.report = dict(workload="world_view_opaque_tonemap_v1", adapter="test GPU", width=1152,
                           height=648, machine="test", os="test", build="release",
                           frame_ms=[10.] * 120, gpu_pass_ms=[1.] * 120)

    def test_summary_and_comparison(self):
        self.assertEqual(summarize(self.report)["gpu_pass_ms"]["p95_ms"], 1.)
        self.assertTrue(compare(self.report, self.report, 1.1, 0.2)["pass"])
        slower = dict(self.report, gpu_pass_ms=[2.] * 120)
        self.assertFalse(compare(slower, self.report, 1.1, 0.2)["pass"])

    def test_rejects_incompatible_and_invalid_reports(self):
        with self.assertRaises(ValueError):
            compare(dict(self.report, adapter="other"), self.report, 1.1, 0.2)
        for samples in ([1.] * 119, [float("nan")] * 120, [0.] * 120):
            with self.subTest(samples=samples[:1]), self.assertRaises(ValueError):
                summarize(dict(self.report, gpu_pass_ms=samples))

    def test_repeated_runs_resist_one_outlier(self):
        normal = {key: self.report[key] for key in ("frame_ms", "gpu_pass_ms")}
        slow = dict(normal, gpu_pass_ms=[3.] * 120)
        baseline = dict(self.report, runs=[normal, normal, normal])
        noisy = dict(self.report, runs=[normal, slow, normal])
        self.assertEqual(summarize_runs(noisy)["gpu_pass_ms"]["p95_ms"], 1.)
        self.assertTrue(compare(noisy, baseline, 1.1, 0.2)["pass"])
        self.assertFalse(compare(dict(self.report, runs=[slow, slow, normal]), baseline, 1.1, 0.2)["pass"])
        with self.assertRaises(ValueError):
            compare(noisy, self.report, 1.1, 0.2)
        with self.assertRaises(ValueError):
            summarize_runs(dict(self.report, runs=[dict(normal, adapter="other")]))


if __name__ == "__main__":
    unittest.main()
