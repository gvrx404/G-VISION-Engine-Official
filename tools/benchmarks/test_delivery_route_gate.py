import json
import os
import tempfile
import unittest
from pathlib import Path

from delivery_route_gate import compare, latest_report, parse_profile


PROFILE = """Adapter: NVIDIA GeForce RTX 3050
Workload: delivery-slice-native-v1
Resolution: 1920x1080; route samples: 247; measured after 15 warmup samples
Delivery: Some(Delivered); ticks: 31595; score: Some(47705)
Fixed simulation tick ms p50/p95/max: 0.0085/0.0120/0.1196
CPU render submission ms p50/p95/max: 0.0909/0.1387/0.1869
GPU render pass ms p50/p95/max: 0.5652/0.7967/0.9492
Renderer tracked GPU payload: 95051260 bytes; offscreen color target: 8294400 bytes
Renderer tracked CPU payload: 262629 bytes; process working set: unavailable
"""


def baseline():
    return {
        "schema": 1,
        "workload": "delivery-slice-native-v1",
        "adapter": "NVIDIA GeForce RTX 3050",
        "resolution": "1920x1080",
        "route_samples": 247,
        "warmup_samples": 15,
        "ticks": 31595,
        "p95_ms": {"fixed_tick": 0.0122, "cpu_submit": 0.13675, "gpu_pass": 0.79615},
        "max_ms": {"fixed_tick": 0.1323, "cpu_submit": 0.2433, "gpu_pass": 0.9841},
        "memory_bytes": {
            "peak_working_set_bytes": 205279232,
            "peak_sampled_private_bytes": 413204480,
            "renderer_tracked_gpu_payload_bytes": 95051260,
            "renderer_tracked_cpu_payload_bytes": 262629,
        },
    }


class DeliveryRouteGateTests(unittest.TestCase):
    def setUp(self):
        self.profile = parse_profile(PROFILE)
        self.memory = {
            "peak_working_set_bytes": 204779520,
            "peak_sampled_private_bytes": 412348416,
            "renderer_tracked_gpu_payload_bytes": 95051260,
            "renderer_tracked_cpu_payload_bytes": 262629,
        }

    def test_profile_parses_route_identity_and_timings(self):
        self.assertEqual(self.profile["route_samples"], 247)
        self.assertEqual(self.profile["ticks"], 31595)
        self.assertEqual(self.profile["p95_ms"]["gpu_pass"], 0.7967)

    def test_matching_profile_passes_timing_and_memory_limits(self):
        result = compare(self.profile, self.memory, baseline(), 1.5)
        self.assertTrue(result["pass"])
        self.assertTrue(result["comparisons"]["gpu_pass_p95_ms"]["pass"])
        self.assertTrue(result["comparisons"]["peak_working_set_bytes"]["pass"])

    def test_render_regression_fails_the_gate(self):
        self.profile["max_ms"]["gpu_pass"] = 2.0
        result = compare(self.profile, self.memory, baseline(), 1.5)
        self.assertFalse(result["pass"])
        self.assertFalse(result["comparisons"]["gpu_pass_max_ms"]["pass"])

    def test_mismatched_adapter_or_route_is_rejected(self):
        self.profile["adapter"] = "Other GPU"
        with self.assertRaisesRegex(ValueError, "adapter"):
            compare(self.profile, self.memory, baseline(), 1.5)

    def test_incomplete_profile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "incomplete"):
            parse_profile("Adapter: NVIDIA GeForce RTX 3050\nWorkload: delivery-slice-native-v1\n")

    def test_invalid_memory_measurement_is_rejected(self):
        self.memory["peak_working_set_bytes"] = -1
        with self.assertRaisesRegex(ValueError, "memory value"):
            compare(self.profile, self.memory, baseline(), 1.5)

    def test_invalid_baseline_timing_is_rejected(self):
        reference = baseline()
        reference["p95_ms"]["gpu_pass"] = float("nan")
        with self.assertRaisesRegex(ValueError, "p95_ms timing"):
            compare(self.profile, self.memory, reference, 1.5)

    def test_latest_report_selects_newest_complete_capture(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            reports = []
            for name, working_set in (("older", 10), ("newer", 20)):
                report = root / name / "memory-report.json"
                report.parent.mkdir()
                report.write_text(json.dumps({
                    "route_profile": PROFILE,
                    "peak_working_set_bytes": working_set,
                    "peak_sampled_private_bytes": working_set * 2,
                }), encoding="utf-8")
                os.utime(report, (1 if name == "older" else 2, 1 if name == "older" else 2))
                reports.append(report)
            selected, profile, memory = latest_report(root)

        self.assertEqual(selected.name, "newer")
        self.assertEqual(profile["ticks"], 31595)
        self.assertEqual(memory["peak_working_set_bytes"], 20)

    def test_latest_incomplete_capture_fails_instead_of_using_stale_report(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            older = root / "older" / "memory-report.json"
            older.parent.mkdir()
            older.write_text(json.dumps({
                "route_profile": PROFILE,
                "peak_working_set_bytes": 10,
                "peak_sampled_private_bytes": 20,
            }), encoding="utf-8")
            newer = root / "newer" / "memory-report.json"
            newer.parent.mkdir()
            newer.write_text("{}", encoding="utf-8")
            os.utime(older, (1, 1))
            os.utime(newer, (2, 2))
            with self.assertRaises(KeyError):
                latest_report(root)


if __name__ == "__main__":
    unittest.main()
