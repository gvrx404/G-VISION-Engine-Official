import tempfile
import unittest
from pathlib import Path

from cascade_visual import compare_sequence, FRAMES, STATIC_FRAMES
from visual import PIXELS


class CascadeVisualTests(unittest.TestCase):
    def test_detects_temporal_and_reference_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            actual = Path(temp) / "actual"
            baseline = Path(temp) / "baseline"
            actual.mkdir()
            baseline.mkdir()
            pixels = bytes(PIXELS * 4)
            for name in FRAMES:
                (actual / name).write_bytes(pixels)
                (baseline / name).write_bytes(pixels)
            for name in STATIC_FRAMES:
                (actual / name).write_bytes(pixels)
            self.assertTrue(compare_sequence(actual, baseline)["pass"])
            (actual / FRAMES[1]).write_bytes(bytes([255]) * len(pixels))
            (actual / STATIC_FRAMES[0]).write_bytes(bytes([255]) * len(pixels))
            report = compare_sequence(actual, baseline)
            self.assertFalse(report["pass"])
            self.assertFalse(report["fixed_camera"][STATIC_FRAMES[0]]["pass"])
            self.assertFalse(report["frames"][FRAMES[1]]["pass"])
